"""Which device a native VJP certificate must attest for `exact_device` scope.

Host-free: the attestation is synthetic and nothing launches. The generic
`rocm` target names no chip, so its expected arch is the chip the executor
stamped as `evidence_target`. It used to be hard-wired to gfx1151, so a public
ROCm VJP that ran and attested on gfx1201 recorded `runtime_unattested`
(`test_gfx1201_public_attention_native_backward`, 4 of 4 on Tajasarus).
"""

from __future__ import annotations

import numpy as np
import pytest

from tessera.compiler import native_vjp_plugins as plugins
from tessera.compiler.graph_ir import IROp


@pytest.mark.parametrize("target, evidence_target, expected", [
    ("rocm", "rocm_gfx1201", "gfx1201"),
    ("rocm", "rocm_gfx1151", "gfx1151"),
    ("rocm", "", "gfx1151"),           # no chip named: the old expectation
    ("rocm", "rocm_gfx1200", None),     # a chip without a proof lane
    ("rocm_gfx1201", "", "gfx1201"),
    ("nvidia_sm120", "", "sm_120"),
    ("x86", "", "x86_avx512"),
    ("apple_gpu", "", "apple7"),
    ("cpu", "", None),
])
def test_expected_device_arch(target, evidence_target, expected):
    assert plugins._expected_device_arch(target, evidence_target) == expected


def _attestation(target: str, arch: str) -> dict:
    body = {"schema": "tessera.runtime_physical_execution.v1", "target": target,
            "execution_kind": "native_gpu", "execution_mode": "hip_runtime",
            "device_arch": arch}
    return {**body, "digest": plugins._canonical_digest(body)}


@pytest.mark.parametrize("evidence_target, device_arch, scope", [
    ("rocm_gfx1201", "gfx1201", "exact_device"),
    ("rocm_gfx1151", "gfx1151", "exact_device"),
    # The stamp and the physical device disagree: no proof either way.
    ("rocm_gfx1201", "gfx1151", "runtime_unattested"),
    ("rocm_gfx1151", "gfx1201", "runtime_unattested"),
])
def test_generic_rocm_certificate_scope_follows_the_stamped_chip(
        monkeypatch, evidence_target, device_arch, scope):
    monkeypatch.setattr(plugins, "_EXECUTION_CERTIFICATES", {})
    declaration = plugins.NativeVJPPluginDeclaration(
        family="evidence_scope_probe", graph_consumers=("tessera.probe",),
        schedule_consumer="schedule.probe", tile_consumer="tile.probe",
        target_consumers={"rocm": "rocm.probe"})
    gradient = np.ones(3, np.float32)
    result = plugins.NativeVJPResult(
        gradients=(gradient,),
        execution={"execution_kind": "native_gpu", "execution_mode": "hip_runtime",
                   "evidence_target": evidence_target,
                   "physical_attestation": _attestation("rocm", device_arch)})
    recorded = plugins._record_execution_certificate(
        declaration=declaration,
        source=IROp(result="y", op_name="tessera.probe", operands=["%x"],
                    operand_types=["tensor<3xf32>"]),
        target="rocm", ordered_inputs=(gradient,), out_cotangents=gradient,
        result=result, frontend_certificate=None)
    certificate = recorded.execution["execution_certificate"]
    assert certificate["evidence_scope"] == scope
    plugins.validate_native_vjp_execution_certificate(certificate)
    # The validator re-derives the scope, so a promoted claim is refused.
    if scope == "runtime_unattested":
        forged = {key: value for key, value in certificate.items() if key != "digest"}
        forged["evidence_scope"] = "exact_device"
        forged["digest"] = plugins._canonical_digest(forged)
        with pytest.raises(ValueError, match="invalid evidence scope"):
            plugins.validate_native_vjp_execution_certificate(forged)
