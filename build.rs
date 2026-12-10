use std::env;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::Command;

fn detect_cuda_arch(default_arch: &str) -> String {
    if let Ok(v) = env::var("Q4GEO_CUDA_ARCH") {
        if !v.trim().is_empty() {
            return v.trim().to_string();
        }
    }
    if let Ok(out) = Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .output()
    {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout);
            if let Some(first) = s.lines().next() {
                let clean = first.trim().replace('.', "");
                if !clean.is_empty() && clean.chars().all(|c| c.is_ascii_digit()) {
                    return format!("sm_{}", clean);
                }
            }
        }
    }
    default_arch.to_string()
}

fn find_windows_cuda_path() -> String {
    if let Ok(v) = env::var("CUDA_PATH") {
        if PathBuf::from(&v).join("bin").join("nvcc.exe").exists() {
            return v;
        }
    }
    let root = PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
    if let Ok(rd) = fs::read_dir(&root) {
        let mut versions: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.join("bin").join("nvcc.exe").exists())
            .collect();
        versions.sort();
        if let Some(latest) = versions.pop() {
            return latest.to_string_lossy().to_string();
        }
    }
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6".to_string()
}

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();

    // -------------------------------------------------------------------------
    // macOS (Apple Silicon M1-M5 Native Metal 4 Backend — 100% Standalone)
    // -------------------------------------------------------------------------
    if target_os == "macos" {
        println!("cargo:rerun-if-changed=metal/q4geo_kernels.metal");
        println!("cargo:rerun-if-changed=metal/q4geo_metal.mm");

        let metal_bytes = fs::read("metal/q4geo_kernels.metal")
            .expect("Failed to read metal/q4geo_kernels.metal");
        let hdr_path = out_dir.join("q4geo_metal_src.h");
        {
            let mut f = fs::File::create(&hdr_path).expect("Failed to create q4geo_metal_src.h");
            writeln!(
                f,
                "#pragma once\n#include <stddef.h>\nstatic const char Q4GEO_METAL_KERNEL_SRC[] = {{"
            )
            .unwrap();
            for chunk in metal_bytes.chunks(24) {
                write!(f, "  ").unwrap();
                for &b in chunk {
                    write!(f, "{},", b).unwrap();
                }
                writeln!(f).unwrap();
            }
            writeln!(
                f,
                "  0\n}};\nstatic const size_t Q4GEO_METAL_KERNEL_SRC_LEN = {};",
                metal_bytes.len()
            )
            .unwrap();
        }

        let obj_path = out_dir.join("q4geo_metal.o");
        let lib_path = out_dir.join("libq4geo_metal.a");

        let status = Command::new("clang++")
            .args([
                "-std=c++17",
                "-O3",
                "-ObjC++",
                "-fobjc-arc",
                "-I",
                out_dir.to_str().unwrap(),
                "-c",
                "metal/q4geo_metal.mm",
                "-o",
                obj_path.to_str().unwrap(),
            ])
            .status()
            .expect("Failed to invoke clang++ for Metal backend (install Xcode Command Line Tools)");
        assert!(status.success(), "clang++ compilation of metal/q4geo_metal.mm failed!");

        let status2 = Command::new("ar")
            .args(["rcs", lib_path.to_str().unwrap(), obj_path.to_str().unwrap()])
            .status()
            .expect("Failed to invoke ar");
        assert!(status2.success(), "ar failed!");

        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-lib=static=q4geo_metal");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=c++");
        return;
    }

    // -------------------------------------------------------------------------
    // Windows & Linux (NVIDIA CUDA Backend — Auto-Detects GPU Architecture!)
    // -------------------------------------------------------------------------
    println!("cargo:rerun-if-changed=cuda/q4geo_kernels.cu");
    let cu_src = PathBuf::from("cuda/q4geo_kernels.cu");

    if target_os == "windows" {
        let arch = detect_cuda_arch("sm_89");
        let cuda_path = find_windows_cuda_path();
        let nvcc = PathBuf::from(&cuda_path).join("bin").join("nvcc.exe");
        let obj_path = out_dir.join("q4geo_kernels.obj");
        let lib_path = out_dir.join("q4geo_cuda.lib");

        let status = Command::new(&nvcc)
            .args([
                "-O3",
                "--use_fast_math",
                "-allow-unsupported-compiler",
                &format!("-arch={}", arch),
                "-c",
                cu_src.to_str().unwrap(),
                "-o",
                obj_path.to_str().unwrap(),
            ])
            .status()
            .expect("Failed to invoke nvcc.exe (ensure CUDA 12.x Toolkit is installed)");
        assert!(status.success(), "nvcc.exe compilation failed!");

        let status2 = Command::new("lib.exe")
            .args([
                "/NOLOGO",
                &format!("/OUT:{}", lib_path.to_str().unwrap()),
                obj_path.to_str().unwrap(),
            ])
            .status()
            .expect("Failed to invoke lib.exe (run inside Visual Studio Developer Prompt)");
        assert!(status2.success(), "lib.exe failed!");

        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-search=native={}\\lib\\x64", cuda_path);
        println!("cargo:rustc-link-lib=static=q4geo_cuda");
        println!("cargo:rustc-link-lib=cudart");
        println!("cargo:rustc-link-lib=cublas");
    } else {
        let arch = detect_cuda_arch("sm_89");
        let cuda_home = env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".to_string());
        let nvcc = PathBuf::from(&cuda_home).join("bin").join("nvcc");
        let obj_path = out_dir.join("q4geo_kernels.o");
        let lib_path = out_dir.join("libq4geo_cuda.a");

        let status = Command::new(&nvcc)
            .args([
                "-O3",
                "--use_fast_math",
                &format!("-arch={}", arch),
                "-Xcompiler",
                "-fPIC",
                "-c",
                cu_src.to_str().unwrap(),
                "-o",
                obj_path.to_str().unwrap(),
            ])
            .status()
            .expect("Failed to invoke nvcc (ensure CUDA Toolkit is installed and CUDA_HOME is set)");
        assert!(status.success(), "nvcc compilation of cuda/q4geo_kernels.cu failed!");

        let status2 = Command::new("ar")
            .args(["rcs", lib_path.to_str().unwrap(), obj_path.to_str().unwrap()])
            .status()
            .expect("Failed to invoke ar");
        assert!(status2.success(), "ar failed!");

        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-search=native={}/lib64", cuda_home);
        println!("cargo:rustc-link-lib=static=q4geo_cuda");
        println!("cargo:rustc-link-lib=cudart");
        println!("cargo:rustc-link-lib=cublas");
        println!("cargo:rustc-link-lib=stdc++");
    }
}
