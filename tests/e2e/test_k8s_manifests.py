"""Static checks of the Kubernetes manifests (Harsh). These do NOT replace applying them to a cluster."""

import re
from pathlib import Path

import pytest
import yaml

from opd.config import project_root

K8S = project_root() / "k8s"
IMAGE = "opd-pulse-api:3.0"


def documents(name: str) -> list[dict]:
    return [d for d in yaml.safe_load_all((K8S / name).read_text(encoding="utf-8")) if d]


def all_documents() -> list[dict]:
    return [d for path in sorted(K8S.glob("*.yaml")) for d in documents(path.name)]


@pytest.fixture(scope="module")
def deployment() -> dict:
    return documents("deployment.yaml")[0]


@pytest.fixture(scope="module")
def db_deployment() -> dict:
    return next(d for d in documents("postgres.yaml") if d["kind"] == "Deployment")


def pod_spec(deployment: dict) -> dict:
    return deployment["spec"]["template"]["spec"]


def test_every_manifest_is_valid_yaml_with_kind_and_name():
    for path in sorted(K8S.glob("*.yaml")):
        for doc in documents(path.name):
            assert doc["apiVersion"] and doc["kind"] and doc["metadata"]["name"], path.name


def test_namespace_enforces_the_restricted_pod_security_profile_and_everything_lives_in_it():
    namespace = documents("00-namespace.yaml")[0]
    assert namespace["kind"] == "Namespace" and namespace["metadata"]["name"] == "opd"
    assert namespace["metadata"]["labels"]["pod-security.kubernetes.io/enforce"] == "restricted"
    for doc in all_documents():
        if doc["kind"] != "Namespace":
            assert doc["metadata"]["namespace"] == "opd", (doc["kind"], doc["metadata"]["name"])


def test_api_deployment_gates_traffic_on_readiness_and_not_on_liveness(deployment):
    container = pod_spec(deployment)["containers"][0]
    assert container["readinessProbe"]["httpGet"]["path"] == "/ready"
    assert container["livenessProbe"]["httpGet"]["path"] == "/health"
    assert "startupProbe" in container
    for probe in ("startupProbe", "readinessProbe", "livenessProbe"):
        assert container[probe]["timeoutSeconds"] == 2, probe


def test_api_deployment_is_safe_to_roll(deployment):
    assert deployment["spec"]["replicas"] >= 2
    assert deployment["spec"]["strategy"]["rollingUpdate"]["maxUnavailable"] == 0
    resources = pod_spec(deployment)["containers"][0]["resources"]
    assert resources["requests"] and resources["limits"]


def test_api_pod_and_container_meet_the_restricted_profile(deployment):
    spec = pod_spec(deployment)
    assert spec["securityContext"]["runAsNonRoot"] is True
    assert spec["securityContext"]["runAsUser"] == 10001
    assert spec["securityContext"]["seccompProfile"]["type"] == "RuntimeDefault"
    assert spec["automountServiceAccountToken"] is False
    container = spec["containers"][0]
    context = container["securityContext"]
    assert context["allowPrivilegeEscalation"] is False
    assert context["capabilities"]["drop"] == ["ALL"]
    assert context["readOnlyRootFilesystem"] is True
    mounts = {m["mountPath"]: m["name"] for m in container["volumeMounts"]}
    volumes = {v["name"]: v for v in spec["volumes"]}
    for path in ("/tmp", "/app/data"):               # the only writable places
        assert "emptyDir" in volumes[mounts[path]], path


def test_api_environment_points_to_secrets_and_the_writable_outbox(deployment):
    container = pod_spec(deployment)["containers"][0]
    env = {e["name"]: e for e in container["env"]}
    assert env["OPD_OUTBOX"]["value"] == "/app/data/outbox.jsonl"
    assert env["OPD_API_KEY_SHA256"]["valueFrom"]["secretKeyRef"]["name"] == "opd-api-keys"
    assert env["DATABASE_URL"]["valueFrom"]["secretKeyRef"]["name"] == "opd-db-credentials"
    assert "value" not in env["DATABASE_URL"] and "value" not in env["OPD_API_KEY_SHA256"]


def test_pods_keep_serving_while_the_service_stops_routing_to_them(deployment):
    """Measured on a cluster: without a preStop delay a rolling restart dropped ~2% of requests."""
    spec = pod_spec(deployment)
    pre_stop = spec["containers"][0]["lifecycle"]["preStop"]["exec"]["command"]
    assert pre_stop[0] == "sleep" and int(pre_stop[1]) >= 5
    assert spec["terminationGracePeriodSeconds"] > int(pre_stop[1])


def test_service_is_cluster_ip_and_selects_the_api_pods_and_the_image_matches_compose(deployment):
    service = documents("service.yaml")[0]
    assert service["spec"]["type"] == "ClusterIP"
    assert service["spec"]["selector"] == deployment["spec"]["selector"]["matchLabels"]
    image = pod_spec(deployment)["containers"][0]["image"]
    assert image == IMAGE
    compose = yaml.safe_load(Path(project_root() / "docker-compose.yml").read_text(encoding="utf-8"))
    assert compose["services"]["api"]["image"] == image


def test_pod_disruption_budget_keeps_one_api_pod_available(deployment):
    pdb = documents("pdb.yaml")[0]
    assert pdb["kind"] == "PodDisruptionBudget"
    assert pdb["spec"]["minAvailable"] == 1
    assert pdb["spec"]["selector"]["matchLabels"] == deployment["spec"]["selector"]["matchLabels"]


def test_database_keeps_its_data_on_a_volume_claim_not_an_emptydir(db_deployment):
    claim = next(d for d in documents("postgres.yaml") if d["kind"] == "PersistentVolumeClaim")
    assert claim["metadata"]["name"] == "opd-db-data"
    assert claim["spec"]["resources"]["requests"]["storage"] == "1Gi"
    assert "storageClassName" not in claim["spec"]            # use the cluster's default class
    spec = pod_spec(db_deployment)
    container = spec["containers"][0]
    data_mount = next(m for m in container["volumeMounts"] if m["mountPath"] == "/var/lib/postgresql/data")
    volume = next(v for v in spec["volumes"] if v["name"] == data_mount["name"])
    assert volume["persistentVolumeClaim"]["claimName"] == "opd-db-data"
    env = {e["name"]: e.get("value") for e in container["env"]}
    assert env["PGDATA"] == "/var/lib/postgresql/data/pgdata"


def test_database_runs_as_the_postgres_user_under_the_restricted_profile(db_deployment):
    """uid/gid 70 is `postgres` in postgres:16-alpine (checked with `docker run --rm postgres:16-alpine id postgres`)."""
    spec = pod_spec(db_deployment)
    assert spec["securityContext"]["runAsNonRoot"] is True
    assert {spec["securityContext"][k] for k in ("runAsUser", "runAsGroup", "fsGroup")} == {70}
    assert spec["securityContext"]["seccompProfile"]["type"] == "RuntimeDefault"
    context = spec["containers"][0]["securityContext"]
    assert context["allowPrivilegeEscalation"] is False
    assert context["capabilities"]["drop"] == ["ALL"]
    assert context["readOnlyRootFilesystem"] is True
    mounts = {m["mountPath"] for m in spec["containers"][0]["volumeMounts"]}
    assert {"/var/run/postgresql", "/tmp"} <= mounts


def test_database_url_comes_from_the_secret_that_postgres_also_uses(deployment, db_deployment):
    env = pod_spec(deployment)["containers"][0]["env"]
    reference = next(e for e in env if e["name"] == "DATABASE_URL")["valueFrom"]["secretKeyRef"]
    from_secret = pod_spec(db_deployment)["containers"][0]["envFrom"][0]["secretRef"]["name"]
    assert reference["name"] == from_secret == "opd-db-credentials"
    assert reference["key"] == "DATABASE_URL"


def test_no_secrets_in_manifests():
    """Credentials are created at deploy time by deploy/make_k8s_secret.ps1, never committed."""
    for path in sorted(K8S.glob("*.yaml")):
        text = path.read_text(encoding="utf-8")
        assert not any(d["kind"] == "Secret" for d in documents(path.name)), path.name
        assert "stringData" not in text, path.name
        assert "opd-demo-only" not in text, path.name
        for match in re.finditer(r"PASSWORD:\s*(\S+)", text):
            assert match.group(1).startswith("${"), (path.name, match.group(0))
    compose_text = (project_root() / "docker-compose.yml").read_text(encoding="utf-8")
    assert "opd-demo-only" not in compose_text and "POSTGRES_PASSWORD: opd\n" not in compose_text
    for match in re.finditer(r"PASSWORD:\s*(\S+)", compose_text):
        assert match.group(1).startswith("${"), match.group(0)
    assert re.search(r"DATABASE_URL:\s*\S*:\$\{", compose_text)       # built from variables, not literals


def test_env_files_are_ignored_by_git_except_the_example():
    ignore = (project_root() / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".env" in ignore
    assert (project_root() / ".env.example").exists()
    example = (project_root() / ".env.example").read_text(encoding="utf-8")
    assert "opd-demo-only" not in example
