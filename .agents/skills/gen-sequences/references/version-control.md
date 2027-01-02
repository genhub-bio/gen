# Version control: workspace, branches, history, remotes

Contents: workspace and handles; branches; history; merge, apply and reset; remotes; working
on an experiment; mistakes to avoid.

## Workspace and handles

```python
import gen

repo = gen.Repository("path/to/project", committer="Name", email="name@example.org")
repo.gen_dir
repo.samples
sample = repo.get_sample("parent")         # existing sample in the default collection
graph = sample["chr1"]                     # one graph of that sample, by name
repo.get_sequence_graphs(name=None, sample=None, collection=None)   # sample: name or Sample
repo.get_sequence_graph(graph.id)
```

`gen.Repository(path=None, committer=None, email=None)` opens or initializes a workspace.
Pass the project directory as a string. Gen creates missing directories and opens or
initializes `path/.gen/`. Passing `.gen/` itself creates a nested workspace. Omitting
`path` uses the current directory even when a parent already contains a repository.
Check `repo.gen_dir` before writing. Set `committer` and `email` to attribute operations.

Keep project files alongside `.gen/` and any `.git/` directory. Gen tracks files only
when you import them or [add them as assets](files.md#keeping-other-files).

`repo.samples` lists samples that have sequence graphs. A sample is iterable and indexable (including
negative indices). `sample["chr1"]` gets a graph by name and `"chr1" in sample` tests for one.
Use `repo.get_sample(name, collection=None)` when the sample must already contain graphs
and `repo.new_sample(name, collection=None)` for a non-empty name with no graphs yet. Each checks only
the requested collection and raises `ValueError` if its condition fails. Neither writes
data or reserves a name. Pass the empty handle to `repo.import_sequence(..., sample=sample)`.
Handles obtained before the first import all see subsequent additions.
If several graphs share a name, use
`repo.get_sequence_graphs(name="chr1", sample=sample)` to inspect the candidates.
A sample has `.name`, `.collection`, and `.sequence_graphs`. Graphs expose `.id`
(`HashId`), `.name`, `.sample` (the owning `Sample`), and `.collection`. Pass the typed id, or
its string, to `get_sequence_graph()`.

`HashId` is hashable and compares by value; it identifies graphs, annotations, assets,
operations and branch heads. `str(hash_id)` is the hex digest.

Mutating import/update/edit/copy APIs record operations automatically when the graph connection is
in SQLite autocommit mode. Inside `repo.transaction()` or another open SQL transaction, they join
the working set, so existing graph and sample handles see trial writes while `get_operations()`
continues to show committed history. Raw SQL (`repo.execute(query)` and `repo.query(query)`) is low-level and hidden from the
stubs; use the operation-aware APIs unless you specifically need SQLite transaction control.

## Branches

```text
repo.current_branch
repo.branches
repo.create_branch(name, start=None)
repo.checkout(branch, *, create=False, exist_ok=False, start=None)
repo.delete_branch(branch)
```

`repo.branches` returns a list of `Branch` objects sorted by name, including the
current branch. Use `[branch.name for branch in repo.branches]` for the names.
`repo.current_branch` is a `Branch` or `None`.
Pass a string name to `create_branch` and a name or `Branch` to `checkout` or
`delete_branch`. Creation and checkout both return a
`Branch`. Creation alone leaves the checkout unchanged. To create and switch in one
call, use `repo.checkout("experiment", create=True)`. Add `exist_ok=True` to switch to
an existing branch instead of raising. Both creation methods accept an `Operation`,
its `HashId` or a string ref for `start`. Checkout accepts `start` only with
`create=True` and a new branch name.

`Branch` fields: `name`, `head` (`HashId`), `remote`, `is_current`, `dirty`.

## History

```python
repo.get_operations(branch=None, limit=None)
repo.get_assets(branch=None)
repo.get_working_assets()
```

`get_operations()` returns newest-first `Operation` objects, so `get_operations(limit=1)[0]`
is the latest. `Operation` fields: `id` (`HashId`), `parent_id` (possibly `None`), `committer`, `email`, `date`,
`message`, `is_head`. `get_assets()` returns committed assets for the current branch by default or
for the requested branch. `get_working_assets()` returns that committed materialized view with
pending working-set additions and latest logical-path replacements overlaid. In SQLite autocommit
mode, each successful sequence edit records one operation. Give each transaction a message so the history
reads as a design log.

## Repository transactions

`repo.transaction(message=None)` and `graph.transaction(message=None)` start a
`Transaction` immediately. Put related writes and checks in the same `with` block.
Keep checkout, history changes, remote sync and file exports outside it. A branch
switch or a file write cannot be undone by rolling back a graph edit.

Assume the parent sample contains a graph named `vector` with sequence
`AAAACCCCGGGGTTTT`. Group one design step so the edits succeed or fail together.

```python
source = repo.get_sample("parent")
with repo.transaction("Swap the motif in design") as transaction:
    design = source.copy("design")
    graph = design["vector"]
    allele = graph.replace((graph[4], graph[7]), "ACAC")
    graph.add_annotation(allele.locus, "motif")
    assert graph.region("vector:0-16").sequence == "AAAAACACGGGGTTTT"
    assert graph.get_annotation("motif").locus == allele.locus
    transaction.rollback()                        # last line, while still trying things out
```

To keep the result, rerun the whole block without the rollback. Normal exit commits
with the message supplied to `repo.transaction`. To override it, replace the rollback
with `transaction.commit("Replace CCCC with ACAC in design and annotate the motif")`
as the final line **inside** the block.

| To | Do |
|---|---|
| keep everything as one entry | `transaction.commit(message)` as the last line, or let the block end to use the message given to `transaction()` |
| discard everything | `transaction.rollback()` as the last line, or let an exception leave the block |
| drop only the latest change | `transaction.undo()` |
| undo the latest commit | Check for a parent and a clean working tree first. See [Merge, apply and reset](#merge-apply-and-reset) |

- **Keep `rollback()` and `commit()` last.** Both close the transaction. Later edits join any
  enclosing transaction or commit individually.
- **After a rollback, start again from the top.** Samples, graphs and loci created inside the
  block no longer exist.
- **Do not catch an exception inside the block and carry on**, or the edits made before it are
  still committed.
- **Use the `repo` the graph came from.** A second `gen.Repository(...)` on the same workspace is a
  separate connection, so its transaction does not hold this graph's edits and they commit on their
  own. In a function that only receives a graph, use `graph.transaction("message")`. It also covers
  other graphs on that same connection.

### `python -c`, heredocs and scripts

Run this example from the project root. It assumes a parent sample with a graph named
`vector` at least eight bases long.
Each run is a new process. A later run only sees committed changes. A heredoc lets
you keep the whole step in one `with` block.

```bash
python - <<'PY'
import gen

repo = gen.Repository()
source = repo.get_sample("parent")
with repo.transaction("Swap the motif in design") as transaction:
    graph = source.copy("design")["vector"]
    allele = graph.replace((graph[4], graph[7]), "ACAC")
    assert allele.locus.sequence == "ACAC"
print(repo.get_operations(limit=1)[0].message)   # confirm it was recorded
PY
```

For a trial run, end the block with `transaction.rollback()` and omit the history
printout. To save the result, rerun without the rollback. With a bare
`transaction = repo.transaction()`, the script can exit successfully and silently
lose all edits if you forget `commit()`. To keep intermediate results between
runs, commit them to a scratch branch.

In a notebook, a transaction opened without `with` stays open across cells, also after a failed
cell, until `commit()` or `rollback()`. Other processes may be unable to write until then.

### Nesting and details

An outer transaction opens a SQLite transaction; each nested transaction creates a SQLite
savepoint. Nested contexts close in reverse order, following SQLite's savepoint stack. Transactions
can nest inside an already-open SQL transaction, including one with existing working changes. Each
successful tracked edit can be undone with `transaction.undo()`, which rolls back the newest successful
operation savepoint on the connection and returns whether it found one. A failed operation rolls back only
that operation. Only undo writes made in the current scope. Undoing across a nested
boundary can invalidate the inner savepoint.

Successful context exit commits remaining changes. Exceptions and `transaction.rollback()`
roll back the active scope. The commit message comes from `transaction.commit(message=None)`, the context's optional
message, or the remaining operation messages joined in creation order. Raw SQL-only changes use
`Update repository`. An inner commit releases its savepoint and returns `None`; an outermost commit
creates one Dolt history entry and returns its `Operation`, or returns `None` when empty. Annotation
imports return `None` while a SQL transaction is open because their history id is assigned by the
outermost commit.

File blobs are content-addressed cache files; after rollback, newly stored bytes can remain without
graph asset metadata.

Once the outermost transaction commits or rolls back, later writes commit normally even if the
Python `with` block has not exited. An inner commit leaves its parent transaction open. Remote
synchronization refreshes the graph connection and should run outside an open transaction; the shared
context refuses to replace a connection with an active SQL transaction. Remote configuration is stored in a separate
database and remains changed if a graph transaction rolls back. Raw SQL through `execute()` and
`query()` is available inside a transaction. `get_assets()` always reads committed assets, including when
the current branch is requested explicitly. Use `get_working_assets()` for the current working view.

## Merge, apply and reset

```text
repo.merge(branch)
repo.apply(operation)
repo.reset(operation)
```

`merge()`, `apply()`, and `reset()` return the resulting HEAD `Operation`; apply/reset accept
an `Operation`, its `HashId` or a string ref. `merge()` adopts another branch's operations
into the current one, `apply()` applies a given operation to the current branch, and `reset()` hard-resets the current
branch. Re-query graphs and samples after history changes instead of reusing handles
from another state.

To undo the latest commit, reset to its parent:

```python
operation = repo.get_operations(limit=1)[0]
if operation.parent_id is not None:
    repo.reset(operation.parent_id)
```

The CLI equivalent is `gen reset <parent hash>`. Reset discards uncommitted changes
and moves the branch back to the operation you name. Confirm with the user first.
The exception is your own latest unpushed commit when the working tree is clean.

## Remotes

```text
gen.clone(url, path=None, committer=None, email=None)
repo.remotes
repo.default_remote
repo.add_remote(name, url)
repo.remove_remote(remote)
repo.set_default_remote(remote=None)
repo.set_branch_remote(remote=None)
repo.fetch(remote=None, branch=None)
repo.pull(remote=None, branch=None)
repo.push(remote=None, branch=None, force=False)
```

`clone()` returns an open `Repository`. Pass a destination that does not exist, is empty, or
only holds a freshly initialized workspace; do not copy files into `.gen` by hand. The clone
registers `origin`. Check `cloned.current_branch` on the returned repository before switching branches.
`add_remote()` + `pull()` is for a repository that already has history. `add_remote()`
returns a `Remote` with `.name` and `.url`. Remote arguments accept a name or `Remote`; branch
arguments accept a name or `Branch`. Omitted remote/branch follows repository defaults and
branch tracking. Passing no remote to the setters clears that configuration.
`set_branch_remote()` applies to the current branch.

Check out the intended local branch before pulling. Fetch updates a remote-tracking
ref without changing checkout. Pull merges remote state and transfers assets.
Push updates the remote. These methods return `None` and refresh the
repository connection. Re-query graphs and samples after sync instead of relying on
previously held handles from another state. Pushing is outward-facing and `force=True`
overwrites remote history: confirm both with the user.

## Working on an experiment

Keep branch changes outside the transaction. If a check fails, the experiment branch
still exists, but neither the import nor the edit is recorded. The `finally` block
switches back after the transaction closes.

```python
original_branch = repo.current_branch
if original_branch is None:
    raise RuntimeError("Check out a starting branch first")
repo.checkout("design-experiment", create=True)
try:
    with repo.transaction("Create a vector and change the downstream motif"):
        graph = repo.import_sequence("AAAACCCC", name="vector", sample="design")
        site = graph.region("vector:4-8")
        graph.replace((site.start, site.end), "GGGG")
        assert graph[:].sequence == "AAAAGGGG"
    print(repo.get_operations(limit=1)[0].message)
finally:
    repo.checkout(original_branch)
# Merge only when the requested workflow calls for adopting the experiment.
# repo.merge("design-experiment")
```

Use a branch when a change is exploratory, when the user wants to compare designs without
touching the baseline, or before a risky bulk update. Use `sample.copy()` (`design.md`) when
you only need an independent copy of a sample inside one branch. Operation diffs and patches
have no Python binding; use the Gen CLI for them.

## Mistakes to avoid

- Exporting a FASTA "as a backup" before editing. History already holds every prior state.
- Calling `checkout()` and then continuing with handles obtained on the other branch.
- Merging or resetting without being asked to adopt or discard work, other than undoing your own
  latest, unpushed commit.
- Re-running a cell that creates a branch without `exist_ok=True`, or a `sample.copy()` to a name that already exists (`copy` has no `exist_ok`).
- Switching to the CLI after a `TypeError`; check the signature in the stub instead.
