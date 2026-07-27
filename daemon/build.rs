fn main() {
    println!("cargo:rustc-link-lib=nvidia-ml");
    println!("cargo:rustc-link-search=/usr/lib");

    println!("cargo:rustc-link-lib=cupti");
    println!("cargo:rustc-link-search=/opt/cuda/lib64");
    println!("cargo:rustc-link-search=/opt/cuda/targets/x86_64-linux/lib");
}
