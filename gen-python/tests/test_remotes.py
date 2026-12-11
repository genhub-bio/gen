"""Exercise the installed extension's remote API without a live GenHub account."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path, PurePath
import subprocess
import tempfile
from queue import Empty, Queue
from threading import Thread
import unittest
from urllib.request import url2pathname
from unittest.mock import patch

import gen


def archived_asset_bytes_by_id(repository):
    """Read reachable local assets from the content-addressed archive directory."""
    asset_refs = {
        asset_id: (uri, checksum)
        for asset_id, uri, checksum in repository.query(
            "SELECT lower(hex(id)), uri, checksum FROM gen_asset_refs"
        )
    }
    reachable_asset_ids = {str(asset.id) for asset in repository.get_assets()}
    asset_directory = repository.gen_dir / "assets"
    archived_assets = {}

    for asset_id in reachable_asset_ids:
        uri, checksum = asset_refs[asset_id]
        if not uri.startswith("file://"):
            raise AssertionError(f"asset {asset_id} is not locally archived")
        suffix = Path(url2pathname(uri.removeprefix("file://"))).name.partition(".")[2]
        filename = f"{checksum.hex()}.{suffix}" if suffix else checksum.hex()
        archived_assets[asset_id] = (asset_directory / filename).read_bytes()

    return archived_assets


@contextmanager
def genhub_server(respond):
    requests = []
    assets = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, dict(self.headers), body))
            status, response = respond(self.path, self.headers, body)
            payload = json.dumps(response).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            asset_id = self.path.rsplit("/", 1)[-1]
            content = assets.get(asset_id)
            if content is None:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_PUT(self):
            length = int(self.headers.get("Content-Length", 0))
            content = self.rfile.read(length)
            asset_id = self.path.rsplit("/", 1)[-1]
            assets[asset_id] = content
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *_arguments):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield (
            f"http://127.0.0.1:{server.server_port}/repos/test/repository",
            requests,
            assets,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@contextmanager
def direct_gcs_database(local_database):
    """Seed a graph into a test GCS server for the production direct-read path."""
    repository_root = Path(__file__).resolve().parents[2]
    build = subprocess.run(
        [
            "cargo",
            "build",
            "--locked",
            "--message-format=json-render-diagnostics",
            "--manifest-path",
            str(repository_root / "gen-python" / "Cargo.toml"),
            "--example",
            "remote_gcs_fixture",
            "--features",
            "abi3,extension-module",
        ],
        cwd=repository_root,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    if build.returncode != 0:
        raise RuntimeError(
            "Could not build the direct GCS fixture:\n" + build.stderr[-4000:]
        )
    executable = None
    for line in build.stdout.splitlines():
        try:
            artifact = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            artifact.get("reason") == "compiler-artifact"
            and artifact.get("target", {}).get("name") == "remote_gcs_fixture"
        ):
            executable = artifact.get("executable")
            break
    if executable is None:
        raise RuntimeError("Cargo did not report the direct GCS fixture executable")

    stderr_file = tempfile.TemporaryFile(mode="w+t")
    process = subprocess.Popen(
        [executable, str(local_database)],
        cwd=repository_root,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=stderr_file,
        text=True,
        bufsize=1,
    )
    ready_uri = Queue()
    Thread(
        target=lambda: ready_uri.put(process.stdout.readline()),
        daemon=True,
    ).start()
    failed = False

    def fixture_failure(message):
        stderr_file.flush()
        stderr_file.seek(0)
        details = stderr_file.read().strip()
        if details:
            if len(details) > 8000:
                details = f"{details[:4000]}\n... stderr omitted ...\n{details[-4000:]}"
            message = f"{message}\n{details}"
        return RuntimeError(message)

    try:
        try:
            graph_uri = ready_uri.get(timeout=120)
        except Empty as error:
            failed = True
            process.kill()
            process.communicate(timeout=10)
            raise fixture_failure(
                "Timed out starting the direct GCS fixture"
            ) from error
        if not graph_uri:
            failed = True
            if process.poll() is None:
                process.kill()
            process.communicate(timeout=10)
            raise fixture_failure(
                "The direct GCS fixture exited before publishing its URI"
            )

        try:
            yield graph_uri.strip()
        except BaseException:
            failed = True
            raise
    finally:
        try:
            if process.poll() is None:
                try:
                    process.stdin.write("\n")
                    process.stdin.flush()
                except (BrokenPipeError, OSError):
                    pass
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
                    if not failed:
                        raise RuntimeError(
                            "The direct GCS fixture did not stop cleanly"
                        )
            if process.returncode != 0 and not failed:
                raise fixture_failure(
                    f"The direct GCS fixture exited with status {process.returncode}"
                )
        finally:
            if process.stdout is not None:
                process.stdout.close()
            if process.stdin is not None:
                process.stdin.close()
            stderr_file.close()


class RemoteTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="gen-python-remotes-")
        self.root = Path(self.directory.name)
        self.repository = gen.Repository(str(self.root / "local"))

    def import_sequence(self, repository, name):
        fasta = self.root / f"{name}.fa"
        fasta.write_text(f">{name}\nACGTACGT\n")
        repository.import_fasta(str(fasta), collection=name)

    def test_remote_configuration_and_validation(self):
        self.assertFalse(hasattr(self.repository, "login"))
        origin = self.repository.add_remote("origin", (self.root / "upstream").as_uri())
        backup = self.repository.add_remote("backup", (self.root / "backup").as_uri())
        self.assertEqual(
            [remote.name for remote in self.repository.remotes],
            ["backup", "origin"],
        )
        self.repository.set_default_remote(origin)
        self.repository.set_branch_remote("backup")
        self.assertEqual(self.repository.default_remote.name, origin.name)
        self.assertEqual(self.repository.current_branch.remote, backup.name)

        for method in [
            self.repository.set_default_remote,
            self.repository.set_branch_remote,
            self.repository.remove_remote,
            self.repository.push,
            self.repository.pull,
            self.repository.fetch,
        ]:
            with self.subTest(method=method.__name__):
                with self.assertRaises(RuntimeError):
                    method("missing")
                with self.assertRaises(TypeError):
                    method(42)

        self.assertEqual(self.repository.default_remote.name, origin.name)
        self.assertEqual(self.repository.current_branch.remote, backup.name)
        self.repository.set_branch_remote()
        self.repository.set_default_remote()
        self.assertIsNone(self.repository.current_branch.remote)
        self.assertIsNone(self.repository.default_remote)
        self.repository.set_default_remote(origin)
        self.repository.set_branch_remote(origin)
        self.repository.remove_remote(origin)
        self.assertIsNone(self.repository.default_remote)
        self.assertIsNone(self.repository.current_branch.remote)
        with self.assertRaises(RuntimeError):
            self.repository.fetch(origin)

    def test_remote_transfers_reject_invalid_branches(self):
        for action in ["push", "pull", "fetch"]:
            method = getattr(self.repository, action)
            with self.subTest(action=action):
                with self.assertRaises(TypeError):
                    method(branch=42)

    def test_clone_preserves_existing_destination(self):
        destination = self.root / "existing"
        destination.mkdir()
        marker = destination / "keep.txt"
        marker.write_text("preserve me")
        with self.assertRaisesRegex(RuntimeError, "already exists"):
            gen.clone((self.root / "missing").as_uri(), path=str(destination))
        self.assertEqual(marker.read_text(), "preserve me")

        existing_file = self.root / "existing.txt"
        existing_file.write_text("preserve me")
        with self.assertRaisesRegex(RuntimeError, "not an empty directory"):
            gen.clone("not a remote URL", path=existing_file)
        self.assertEqual(existing_file.read_text(), "preserve me")

    @unittest.skipIf(
        os.name == "nt", "native file remote workflows are currently tested on Unix"
    )
    def test_clone_accepts_strings_and_pathlike_destinations(self):
        self.import_sequence(self.repository, "base")
        remote_url = (self.root / "local").as_uri()
        for path_type in [str, Path, PurePath]:
            for existing in [False, True]:
                with self.subTest(path_type=path_type.__name__, existing=existing):
                    destination = self.root / f"clone-{path_type.__name__}-{existing}"
                    if existing:
                        destination.mkdir()
                    cloned = gen.clone(remote_url, path=path_type(destination))
                    self.assertEqual(cloned.current_branch.name, "main")
                    self.assertEqual(len(cloned.get_sequence_graphs()), 1)
                    self.assertTrue((destination / ".gen").is_dir())
        with self.assertRaises(TypeError):
            gen.clone(remote_url, path=42)

    @unittest.skipIf(
        os.name == "nt", "native file remote workflows are currently tested on Unix"
    )
    def test_clone_reuses_freshly_initialized_destination(self):
        self.import_sequence(self.repository, "base")
        destination = self.root / "initialized-first"
        gen.Repository(str(destination))
        cloned = gen.clone((self.root / "local").as_uri(), path=str(destination))
        self.assertEqual(len(cloned.get_sequence_graphs()), 1)

        used = self.root / "initialized-and-used"
        self.import_sequence(gen.Repository(str(used)), "other")
        with self.assertRaisesRegex(RuntimeError, "not an empty directory"):
            gen.clone((self.root / "local").as_uri(), path=str(used))

    @unittest.skipIf(
        os.name == "nt", "native file remote workflows are currently tested on Unix"
    )
    def test_clone_records_the_given_committer(self):
        self.import_sequence(self.repository, "base")
        cloned = gen.clone(
            (self.root / "local").as_uri(),
            path=str(self.root / "identified-clone"),
            committer="Ada Lovelace",
            email="ada@example.com",
        )
        self.import_sequence(cloned, "extra")
        operation = cloned.get_operations()[0]
        self.assertEqual(operation.committer, "Ada Lovelace")
        self.assertEqual(operation.email, "ada@example.com")

    def test_checkout_creates_branch_and_accepts_names_and_objects(self):
        self.import_sequence(self.repository, "base")
        original_head = self.repository.current_branch.head
        branch = self.repository.checkout("golden-gate", create=True)
        self.assertIsInstance(branch, gen.Branch)
        self.assertTrue(branch.is_current)
        self.assertEqual(branch.head, original_head)
        self.repository.checkout("main")
        checked_out = self.repository.checkout(branch)
        self.assertTrue(checked_out.is_current)
        self.assertEqual(checked_out.name, "golden-gate")

        self.repository.checkout("main")
        with self.assertRaises(RuntimeError):
            self.repository.checkout("golden-gate", create=True)
        with self.assertRaises(RuntimeError):
            self.repository.checkout("missing")
        with self.assertRaises(TypeError):
            self.repository.checkout(42, create=True)
        self.assertEqual(self.repository.current_branch.name, "main")
        self.assertEqual(
            [branch.name for branch in self.repository.get_branches()],
            ["golden-gate", "main"],
        )

    def test_http_transfer_failures_leave_repository_usable(self):
        for status in [400, 500]:
            with self.subTest(status=status):
                with genhub_server(lambda *_: (status, {"message": "denied"})) as (
                    url,
                    requests,
                    _assets,
                ):
                    with patch.dict(os.environ, {"GENHUB_API_KEY": "test-key"}):
                        for action in ["push", "pull", "fetch"]:
                            repository = gen.Repository(
                                str(self.root / f"{action}-{status}")
                            )
                            origin = repository.add_remote("origin", url)
                            repository.set_default_remote(origin)
                            with self.assertRaisesRegex(RuntimeError, f"HTTP {status}"):
                                getattr(repository, action)()
                            self.assertEqual(repository.current_branch.name, "main")
                            repository = None
                        failed = self.root / f"clone-{status}"
                        with self.assertRaisesRegex(RuntimeError, f"HTTP {status}"):
                            gen.clone(url, path=str(failed))
                    self.assertEqual(len(requests), 4)
                    self.assertTrue(
                        all(
                            path.endswith("/remote-capability")
                            for path, _, _ in requests
                        )
                    )
                    self.assertEqual(
                        sum(
                            headers.get("x-api-key") == "test-key"
                            for _, headers, _ in requests
                        ),
                        1,
                    )

    # TODO: Re-enable when pulling an explicit non-current branch updates that local branch.
    # dolt_pull currently merges it into the active branch instead; the later checkout also
    # reports uncommitted changes even though status was clean immediately after the pull.
    @unittest.skip(
        "Non-current branch pull updates the active branch and blocks checkout"
    )
    @unittest.skipIf(
        os.name == "nt", "native file remote workflows are currently tested on Unix"
    )
    def test_file_remote_branch_transfers_and_force(self):
        upstream_path = self.root / "upstream"
        upstream = gen.Repository(str(upstream_path))
        self.import_sequence(upstream, "base")
        local = gen.clone(upstream_path.as_uri(), path=str(self.root / "clone"))
        origin = local.default_remote
        self.assertEqual(origin.name, "origin")
        self.assertEqual(local.current_branch.remote, "origin")
        feature = local.create_branch("feature")
        local.checkout(feature)
        self.import_sequence(local, "feature")
        local.checkout("main")
        local.push(origin, feature)
        self.assertEqual(local.current_branch.name, "main")

        upstream = gen.Repository(str(upstream_path))
        upstream.checkout("feature")
        self.import_sequence(upstream, "remote_change")
        upstream.checkout("main")
        original_head = local.current_branch.head
        local.fetch(origin, branch="feature")
        self.assertEqual(local.current_branch.head, original_head)
        self.assertEqual(local.current_branch.name, "main")
        local.pull(origin, feature)
        self.assertEqual(local.current_branch.name, "main")
        local.checkout(feature)
        self.assertEqual(
            local.current_branch.head,
            next(
                branch.head
                for branch in upstream.get_branches()
                if branch.name == "feature"
            ),
        )

        local.reset(local.get_operations()[1])
        with self.assertRaises(RuntimeError):
            local.push(origin)
        local.push(origin, force=True)
        upstream = gen.Repository(str(upstream_path))
        self.assertEqual(
            local.current_branch.head,
            next(
                branch.head
                for branch in upstream.get_branches()
                if branch.name == "feature"
            ),
        )

    def test_http_api_key_covers_graph_assets_and_rejects_legacy_push(self):
        upstream_path = self.root / "upstream"
        upstream = gen.Repository(str(upstream_path))
        self.import_sequence(upstream, "base")

        # Return the complete reachable inventory on every transfer query. GenHub validates
        # requests against branch history, which includes each archived FASTA and its indexes.
        known_assets = archived_asset_bytes_by_id(upstream)
        del upstream
        server_origin = {}

        def respond(path, headers, _body):
            if headers.get("x-api-key") != "accepted-test-key":
                return 401, {"message": "private repository"}
            if path.endswith("/remote-capability"):
                return 200, {
                    "remote_url": graph_uri,
                    "expires_at": "2035-01-01T00:00:00Z",
                    "default_branch": "main",
                    "transfer_id": "00000000-0000-0000-0000-000000000001",
                }
            if path.endswith("/asset-transfers"):
                return 200, {
                    "assets": [
                        {
                            "id": asset_id,
                            "url": f"{server_origin['url']}/assets/{asset_id}",
                        }
                        for asset_id in known_assets
                    ]
                }
            return 200, {"assets": []}

        with (
            direct_gcs_database(upstream_path / ".gen" / "default.db") as graph_uri,
            genhub_server(respond) as (url, requests, served_assets),
        ):
            server_origin["url"] = url.split("/repos/", 1)[0]
            served_assets.update(known_assets)
            with patch.dict(os.environ, {"GENHUB_API_KEY": "accepted-test-key"}):
                local = gen.clone(url, path=str(self.root / "clone"))
                self.assertEqual(
                    archived_asset_bytes_by_id(local),
                    known_assets,
                    "clone should download the reachable graph assets",
                )
                local.fetch()
                local.pull()
                self.import_sequence(local, "local_change")
                local_assets = archived_asset_bytes_by_id(local)
                local_only_asset_ids = local_assets.keys() - known_assets.keys()
                self.assertTrue(
                    local_only_asset_ids,
                    "local import should add archived assets",
                )
                with self.assertRaisesRegex(
                    RuntimeError, "did not include a direct storage session"
                ):
                    local.push(force=True)
                self.assertTrue(
                    local_only_asset_ids.isdisjoint(served_assets.keys()),
                    "rejected legacy push must not upload local-only assets",
                )
            authenticated = [
                (path, body)
                for path, headers, body in requests
                if headers.get("x-api-key") == "accepted-test-key"
            ]
            capabilities = [
                body
                for path, body in authenticated
                if path.endswith("/remote-capability")
            ]
            self.assertEqual(
                [body["operation"] for body in capabilities],
                ["clone", "pull", "pull", "push"],
            )
            self.assertTrue(capabilities[3]["force"])
            self.assertGreaterEqual(
                sum(path.endswith("/asset-transfers") for path, _ in authenticated),
                1,
            )
            self.assertEqual(
                sum(
                    path.endswith("/asset-transfers/complete")
                    for path, _ in authenticated
                ),
                0,
            )
            self.assertEqual(
                local.default_remote.url, url.replace("/repos/", "/api/repos/")
            )


if __name__ == "__main__":
    unittest.main()
