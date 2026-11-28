"""Static checks of the V4 container files (docker-compose.v4.yml, k8s/v4). They do NOT replace running them: the run found
that a tmpfs mount is root-owned and the non-root user could not write the outbox (PermissionError)."""

import yaml

from opd.config import project_root

ROOT = project_root()
WRITABLE = ("/app/data", "/app/state", "/app/results/ops")
NON_ROOT_UID = 10001


def test_compose_v4_tmpfs_folders_are_owned_by_the_non_root_user():
    compose = yaml.safe_load((ROOT / "docker-compose.v4.yml").read_text(encoding="utf-8"))
    api = compose["services"]["api"]
    assert api["read_only"] is True and api["cap_drop"] == ["ALL"]
    mounts = {entry.split(":", 1)[0]: entry for entry in api["tmpfs"]}
    assert "/tmp" in mounts
    for path in WRITABLE:                                    # a bare `- /app/data` would be root-owned and unwritable
        assert f"uid={NON_ROOT_UID}" in mounts[path] and f"gid={NON_ROOT_UID}" in mounts[path], path
    assert api["environment"]["OPD_PROFILE"] == "v4"


def test_k8s_v4_pod_has_a_volume_for_every_writable_path_and_the_v4_settings():
    docs = list(yaml.safe_load_all((ROOT / "k8s" / "v4" / "deployment.yaml").read_text(encoding="utf-8")))
    spec = docs[0]["spec"]["template"]["spec"]
    container = spec["containers"][0]
    assert docs[0]["metadata"]["namespace"] == "opd-v4" and container["image"] == "opd-pulse-api:4.0"
    assert container["securityContext"]["readOnlyRootFilesystem"] is True
    mounted = {m["mountPath"]: m["name"] for m in container["volumeMounts"]}
    volumes = {v["name"]: v for v in spec["volumes"]}
    for path in ("/tmp", *WRITABLE):
        assert "emptyDir" in volumes[mounted[path]], path
    env = {e["name"]: e.get("value") for e in container["env"]}
    assert env["OPD_PROFILE"] == "v4" and env["OPD_MODEL_DIR"] == "/app/models/champion_v4"
    assert env["OPD_ACTIVE_POINTER"].startswith("/app/state/")


def test_k8s_v4_objects_are_all_in_the_v4_namespace_and_the_kustomization_lists_every_file():
    folder = ROOT / "k8s" / "v4"
    kustomization = yaml.safe_load((folder / "kustomization.yaml").read_text(encoding="utf-8"))
    files = sorted(p.name for p in folder.glob("*.yaml") if p.name != "kustomization.yaml")
    assert sorted(kustomization["resources"]) == files
    for name in files:
        for doc in yaml.safe_load_all((folder / name).read_text(encoding="utf-8")):
            if doc and doc["kind"] != "Namespace":
                assert doc["metadata"]["namespace"] == "opd-v4", (name, doc["metadata"]["name"])


def test_the_dockerfile_creates_the_writable_folders_for_the_non_root_user():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert f"--uid {NON_ROOT_UID}" in text
    for path in WRITABLE:
        assert path in text
