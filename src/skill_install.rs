use std::{
    fs, io,
    path::{self, Path, PathBuf},
};

use include_dir::{Dir, include_dir};

static SKILL: Dir<'_> = include_dir!("$OUT_DIR/gen-sequences");

/// Install the bundled skill, overwriting bundled files and returning its absolute path.
///
/// # Errors
///
/// Returns an I/O error if the destination cannot be created or written.
pub fn install_skill(skills_directory: Option<&Path>) -> io::Result<PathBuf> {
    let directory = path::absolute(skills_directory.unwrap_or(Path::new(".agents/skills")))?;
    let destination = directory.join("gen-sequences");
    fs::create_dir_all(&destination)?;
    SKILL.extract(&destination)?;
    Ok(destination)
}

#[cfg(test)]
mod tests {
    use super::SKILL;

    #[test]
    fn test_bundled_skill_refresh_instruction() {
        let page = SKILL.get_file("SKILL.md").unwrap().contents_utf8().unwrap();
        let instruction = page
            .lines()
            .find(|line| line.contains("This skill is for Gen"))
            .unwrap();
        assert!(instruction.contains(env!("CARGO_PKG_VERSION")));
        assert!(instruction.contains("gen.install_skill("));
    }
}
