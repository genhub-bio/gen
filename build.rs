use std::{
    env, fs, io,
    path::{Path, PathBuf},
};

const SOURCE: &str = ".agents/skills/gen-sequences";

// Keep the refresh instruction on one removable line for customized installations.
const REFRESH: &str = concat!(
    "This skill is for Gen ",
    env!("CARGO_PKG_VERSION"),
    ". ",
    "If `gen.__version__` differs, run `gen.install_skill(skills_directory)` ",
    "with the absolute path of the directory containing this `gen-sequences` folder, ",
    "then reload this skill. If the path is unknown, ask the user."
);

// Stage the whole skill for include_dir! without modifying the checkout.
fn stage_directory(source: &Path, destination: &Path) -> io::Result<()> {
    fs::create_dir(destination)?;
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let target = destination.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            stage_directory(&entry.path(), &target)?;
        } else {
            fs::write(target, fs::read(entry.path())?)?;
        }
    }
    Ok(())
}

fn stage_skill() -> io::Result<()> {
    println!("cargo::rerun-if-changed={SOURCE}");
    let destination =
        PathBuf::from(env::var_os("OUT_DIR").expect("should have Cargo output directory"))
            .join("gen-sequences");
    // Cargo reuses OUT_DIR. Drop stale references when the source tree shrinks.
    if destination.exists() {
        fs::remove_dir_all(&destination)?;
    }
    stage_directory(Path::new(SOURCE), &destination)?;
    let routing_page = destination.join("SKILL.md");
    let page = fs::read_to_string(&routing_page)?;
    let (header, body) = page
        .split_once("## Before anything else")
        .ok_or_else(|| io::Error::other("missing skill introduction"))?;
    // An install into the checkout may have left an earlier version line.
    let header = header
        .split_inclusive('\n')
        .filter(|line| !line.starts_with("This skill is for Gen "))
        .collect::<String>();
    let header = header.trim_end();
    fs::write(
        routing_page,
        format!("{header}\n\n{REFRESH}\n\n## Before anything else{body}"),
    )
}

fn main() -> io::Result<()> {
    stage_skill()
}
