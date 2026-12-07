//! Zero-VRAM PLE N-gram Embedding Table + Direct-IO Embed Table!
//!   - Standard mode: mmap `ple_ngram_int4.safetensors` (~10.56 GB virtual, 0 MB VRAM)
//!   - BIM-4GB Direct-IO mode (`direct_io = true`): ZERO 10.56 GB RAM mapping! Reads ONLY 16 x 64 bytes = 1 KB/token
//!     directly via file seek+read (< 0.01 GB total RAM!). Same for `embed_tokens` (4 KB/token instead of 1.01 GB RAM!).
use crate::bim_viewport::parse_safetensors_offsets;
use half::f16;
use memmap2::Mmap;
use safetensors::SafeTensors;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

pub enum PleBacking {
    Mmap {
        _mmap: Mmap,
        q_ptr: *const u8,
        s_ptr: *const u16,
    },
    DirectIo {
        file: File,
        q_base: u64,
        s_base: u64,
    },
}

unsafe impl Send for PleBacking {}
unsafe impl Sync for PleBacking {}

pub struct PleRamTable {
    backing: PleBacking,
    pub multipliers: [i64; 3],
    pub head_vocab_sizes: [i64; 16],
    pub head_offsets: [i64; 16],
    pub eos_id: i64,
    pub prev_tokens: [i64; 2],
}

impl PleRamTable {
    pub fn load(
        model_dir: &Path,
        multipliers: [i64; 3],
        head_vocab_sizes: [i64; 16],
        head_offsets: [i64; 16],
        eos_id: i64,
        direct_io: bool,
    ) -> Self {
        let path = model_dir.join("ple_ngram_int4.safetensors");
        let backing = if direct_io {
            let offs = parse_safetensors_offsets(&path);
            let q_base = offs["model.layers.1.ple.ple_embedding.ngram_embedding.q_packed"].0;
            let s_base = offs["model.layers.1.ple.ple_embedding.ngram_embedding.scales"].0;
            let file = File::open(&path).expect("Failed to open ple_ngram_int4.safetensors for Direct-IO");
            PleBacking::DirectIo { file, q_base, s_base }
        } else {
            let file = File::open(&path).expect("Failed to open ple_ngram_int4.safetensors");
            let mmap = unsafe { Mmap::map(&file).expect("Failed to mmap ple_ngram_int4.safetensors") };
            let st = SafeTensors::deserialize(&mmap).expect("Invalid ple_ngram_int4.safetensors");
            let qt = st.tensor("model.layers.1.ple.ple_embedding.ngram_embedding.q_packed").unwrap();
            let sc = st.tensor("model.layers.1.ple.ple_embedding.ngram_embedding.scales").unwrap();
            PleBacking::Mmap {
                q_ptr: qt.data().as_ptr(),
                s_ptr: sc.data().as_ptr() as *const u16,
                _mmap: mmap,
            }
        };
        Self {
            backing,
            multipliers,
            head_vocab_sizes,
            head_offsets,
            eos_id,
            prev_tokens: [eos_id, eos_id],
        }
    }

    pub fn reset(&mut self) {
        self.prev_tokens = [self.eos_id, self.eos_id];
    }

    pub fn lookup_step(&mut self, tok_id: i64, out_2048: &mut [f32; 2048]) {
        let t0 = tok_id;
        let (t1, t2) = if self.prev_tokens[1] == self.eos_id {
            (self.eos_id, self.eos_id)
        } else if self.prev_tokens[0] == self.eos_id {
            (self.prev_tokens[1], self.eos_id)
        } else {
            (self.prev_tokens[1], self.prev_tokens[0])
        };

        self.prev_tokens[0] = self.prev_tokens[1];
        self.prev_tokens[1] = tok_id;

        let mixed2 = (t0.wrapping_mul(self.multipliers[0])) ^ (t1.wrapping_mul(self.multipliers[1]));
        let mixed3 = mixed2 ^ (t2.wrapping_mul(self.multipliers[2]));

        match &mut self.backing {
            PleBacking::Mmap { q_ptr, s_ptr, .. } => {
                for h in 0..16 {
                    let mixed = if h < 8 { mixed2 } else { mixed3 };
                    let row = (mixed.rem_euclid(self.head_vocab_sizes[h]) + self.head_offsets[h]) as usize;
                    let scale = unsafe { f16::from_bits(*s_ptr.add(row)).to_f32() };
                    let row_q = unsafe { std::slice::from_raw_parts(q_ptr.add(row * 64), 64) };
                    let dst = &mut out_2048[h * 128..(h + 1) * 128];
                    for j in 0..64 {
                        let byte = row_q[j];
                        dst[j * 2] = (((byte & 0x0F) as i32) - 8) as f32 * scale;
                        dst[j * 2 + 1] = ((((byte >> 4) & 0x0F) as i32) - 8) as f32 * scale;
                    }
                }
            }
            PleBacking::DirectIo { file, q_base, s_base } => {
                let mut row_q = [0u8; 64];
                let mut sc_buf = [0u8; 2];
                for h in 0..16 {
                    let mixed = if h < 8 { mixed2 } else { mixed3 };
                    let row = (mixed.rem_euclid(self.head_vocab_sizes[h]) + self.head_offsets[h]) as u64;
                    file.seek(SeekFrom::Start(*s_base + row * 2)).unwrap();
                    file.read_exact(&mut sc_buf).unwrap();
                    let scale = f16::from_bits(u16::from_le_bytes(sc_buf)).to_f32();
                    file.seek(SeekFrom::Start(*q_base + row * 64)).unwrap();
                    file.read_exact(&mut row_q).unwrap();
                    let dst = &mut out_2048[h * 128..(h + 1) * 128];
                    for j in 0..64 {
                        let byte = row_q[j];
                        dst[j * 2] = (((byte & 0x0F) as i32) - 8) as f32 * scale;
                        dst[j * 2 + 1] = ((((byte >> 4) & 0x0F) as i32) - 8) as f32 * scale;
                    }
                }
            }
        }
    }
}

/// Token embedding table supporting BOTH fast RAM cache (1.01 GB) AND BIM Direct-IO (< 1 MB RAM!)
pub enum EmbedTable {
    Ram(Vec<u16>),
    DirectIo { file: File, base_off: u64 },
}

impl EmbedTable {
    pub fn lookup_vec(&self, tok_id: i32, out_2048: &mut [f32; 2048]) {
        match self {
            EmbedTable::Ram(v) => {
                let off = (tok_id as usize) * 2048;
                for d in 0..2048 {
                    out_2048[d] = f32::from_bits((v[off + d] as u32) << 16);
                }
            }
            EmbedTable::DirectIo { file, base_off } => {
                let mut raw = [0u8; 2048 * 2];
                crate::bim_viewport::pread_exact_at(file, *base_off + (tok_id as u64) * 4096, &mut raw);
                for d in 0..2048 {
                    let bits = u16::from_le_bytes([raw[d * 2], raw[d * 2 + 1]]);
                    out_2048[d] = f32::from_bits((bits as u32) << 16);
                }
            }
        }
    }

    pub fn lookup_hc4(&mut self, tok_id: i32, out_8192: &mut [f32; 8192]) {
        match self {
            EmbedTable::Ram(v) => {
                let off = (tok_id as usize) * 2048;
                for d in 0..2048 {
                    let val = f32::from_bits((v[off + d] as u32) << 16);
                    out_8192[d] = val;
                    out_8192[2048 + d] = val;
                    out_8192[4096 + d] = val;
                    out_8192[6144 + d] = val;
                }
            }
            EmbedTable::DirectIo { file, base_off } => {
                let mut raw = [0u8; 2048 * 2];
                file.seek(SeekFrom::Start(*base_off + (tok_id as u64) * 4096)).unwrap();
                file.read_exact(&mut raw).unwrap();
                for d in 0..2048 {
                    let bits = u16::from_le_bytes([raw[d * 2], raw[d * 2 + 1]]);
                    let val = f32::from_bits((bits as u32) << 16);
                    out_8192[d] = val;
                    out_8192[2048 + d] = val;
                    out_8192[4096 + d] = val;
                    out_8192[6144 + d] = val;
                }
            }
        }
    }
}
