use anyhow::{Context, Result, ensure};
use gen_core::DoltHashId;
use gen_models::history::dolt::{
    hash_of, is_ancestor, is_current_branch_dirty, reset_hard, reset_soft,
    set_default_commit_author,
};

use crate::commands::cli_context::CliContext;

pub fn execute(cli_context: &CliContext, base: &str, message: &str, no_gc: bool) -> Result<()> {
    let conn = cli_context.context.graph().conn();
    let head = hash_of(conn, "HEAD").context("Squash requires a checked-out branch")?;
    ensure!(
        !is_current_branch_dirty(conn)?,
        "Commit or discard working changes before squashing"
    );
    let is_merging: bool =
        conn.query_row("SELECT is_merging FROM dolt_merge_status", [], |row| {
            row.get(0)
        })?;
    ensure!(
        !is_merging,
        "Resolve the in-progress merge before squashing"
    );

    let base =
        hash_of(conn, base).with_context(|| format!("Could not resolve squash base {base}"))?;
    ensure!(base != head, "There are no commits after the squash base");
    ensure!(
        is_ancestor(conn, &base, &head)?,
        "The squash base must be an ancestor of HEAD"
    );
    ensure!(
        !message.trim().is_empty(),
        "Provide a nonempty commit message"
    );
    set_default_commit_author(conn, Some(cli_context.context.config().conn()))?;

    // A soft reset keeps the final graph and its operation records in the working set.
    reset_soft(conn, &base.to_string())?;
    let commit: DoltHashId = match conn.query_row(
        "SELECT dolt_commit('-A', '--allow-empty', '-m', ?1)",
        [message],
        |row| row.get(0),
    ) {
        Ok(commit) => commit,
        Err(error) => {
            reset_hard(conn, &head.to_string()).with_context(|| {
                format!("Squash commit failed ({error}) and could not restore {head}")
            })?;
            return Err(error).context("Could not create squash commit");
        }
    };
    println!("Created squash commit {commit}");
    if no_gc {
        return Ok(());
    }
    let result: String = conn
        .query_row("SELECT dolt_gc()", [], |row| row.get(0))
        .with_context(|| {
            format!("Created squash commit {commit}, but database compaction failed")
        })?;
    println!("{result}");
    Ok(())
}
