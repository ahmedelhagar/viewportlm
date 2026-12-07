use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=cuda/q4geo_kernels.cu");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let cu_src = PathBuf::from("cuda/q4geo_kernels.cu");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let arch = env::var("Q4GEO_CUDA_ARCH").unwrap_or_else(|_| {
        if target_os == "windows" {
            "sm_89".to_string()
        } else {
            // Auto-detect via nvidia-smi on Linux!
            if let Ok(out) = Command::new("nvidia-smi")
                .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
                .output()
            {
                let s = String::from_utf8_lossy(&out.stdout);
                if let Some(first) = s.lines().next() {
                    let clean = first.trim().replace('.', "");
                    if !clean.is_empty() {
                        return format!("sm_{}", clean);
                    }
                }
            }
            "sm_90".to_string()
        }
    });

    if target_os == "windows" {
        let cuda_path = env::var("CUDA_PATH")
            .unwrap_or_else(|_| r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6".to_string());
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
            .expect("Failed to invoke nvcc.exe");
        assert!(status.success(), "nvcc compilation failed!");

        // Create static library using lib.exe
        let status2 = Command::new("lib.exe")
            .args([
                "/NOLOGO",
                &format!("/OUT:{}", lib_path.to_str().unwrap()),
                obj_path.to_str().unwrap(),
            ])
            .status()
            .expect("Failed to invoke lib.exe");
        assert!(status2.success(), "lib.exe failed!");

        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-search=native={}\\lib\\x64", cuda_path);
        println!("cargo:rustc-link-lib=static=q4geo_cuda");
        println!("cargo:rustc-link-lib=cudart");
        println!("cargo:rustc-link-lib=cublas");
    } else {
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
            .expect("Failed to invoke nvcc");
        assert!(status.success(), "nvcc compilation failed!");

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
