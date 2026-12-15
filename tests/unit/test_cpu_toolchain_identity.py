"""The ``cpu`` toolchain identity carries the host CPU (X86_ISA_TIER_PLAN §4,
Decision #11).

The CPU JIT compiles for the host and the x86 kernels' speed is a property of
the core, so a CPU measurement taken on one machine must miss on another
rather than describe code that never ran there. The ``/proc/cpuinfo`` lines
below are the first-processor ``model name`` and ``flags`` read on 2026-12-15
from the three Linux fleet boxes (all WSL2): Princess-Luna and Tajasarus report
*identical* flags, so only the model name separates them.
"""
from __future__ import annotations

import platform

import pytest

from tessera.compiler import toolchain_identity as TI

_ZEN5_FLAGS = (
    "fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush mmx fxsr sse sse2 "
    "ht syscall nx mmxext fxsr_opt pdpe1gb rdtscp lm constant_tsc rep_good nopl xtopology tsc_reliable "
    "nonstop_tsc cpuid extd_apicid tsc_known_freq pni pclmulqdq ssse3 fma cx16 sse4_1 sse4_2 movbe popcnt "
    "aes xsave avx f16c rdrand hypervisor lahf_lm cmp_legacy svm cr8_legacy abm sse4a misalignsse "
    "3dnowprefetch osvw topoext perfctr_core ssbd ibrs ibpb stibp vmmcall fsgsbase bmi1 avx2 smep bmi2 "
    "erms invpcid avx512f avx512dq rdseed adx smap avx512ifma clflushopt clwb avx512cd sha_ni avx512bw "
    "avx512vl xsaveopt xsavec xgetbv1 xsaves avx_vnni avx512_bf16 clzero xsaveerptr arat npt nrip_save "
    "tsc_scale vmcb_clean flushbyasid decodeassists pausefilter pfthreshold v_vmsave_vmload avx512vbmi "
    "umip avx512_vbmi2 gfni vaes vpclmulqdq avx512_vnni avx512_bitalg avx512_vpopcntdq rdpid fsrm "
    "avx512_vp2intersect"
)
_ZEN2_FLAGS = (
    "fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush mmx fxsr sse sse2 "
    "ht syscall nx mmxext fxsr_opt pdpe1gb rdtscp lm constant_tsc rep_good nopl xtopology tsc_reliable "
    "nonstop_tsc cpuid extd_apicid tsc_known_freq pni pclmulqdq ssse3 fma cx16 sse4_1 sse4_2 movbe popcnt "
    "aes xsave avx f16c rdrand hypervisor lahf_lm cmp_legacy svm cr8_legacy abm sse4a misalignsse "
    "3dnowprefetch osvw topoext perfctr_core ssbd ibpb stibp vmmcall fsgsbase bmi1 avx2 smep bmi2 rdseed "
    "adx smap clflushopt clwb sha_ni xsaveopt xsavec xgetbv1 xsaves clzero xsaveerptr arat npt nrip_save "
    "tsc_scale vmcb_clean flushbyasid decodeassists pausefilter pfthreshold v_vmsave_vmload umip rdpid"
)
_TAJASARUS = "AMD Ryzen 7 9800X3D 8-Core Processor"
_PRINCESS_LUNA = "AMD RYZEN AI MAX+ 395 w/ Radeon 8060S"
_SUPER_BEAR = "AMD Ryzen Threadripper 3970X 32-Core Processor"


def _cpuinfo(model: str, flags: str, processors: int = 2) -> str:
    block = f"processor\t: {{n}}\nvendor_id\t: AuthenticAMD\nmodel name\t: {model}\nflags\t\t: {flags}\n\n"
    return "".join(block.format(n=n) for n in range(processors))


def _components(model: str, flags: str) -> dict[str, str]:
    return TI.cpu_identity_components("x86_64", TI.parse_proc_cpuinfo(_cpuinfo(model, flags)))


def _identity(components: dict[str, str]) -> TI.ToolchainIdentity:
    return TI.ToolchainIdentity("cpu", {"llvm_mlir": "23.1.1", **components})


@pytest.fixture(autouse=True)
def _fresh_identity_cache():
    TI.clear_identity_cache()
    yield
    TI.clear_identity_cache()


def test_fleet_hosts_get_their_level_and_features():
    zen5 = _components(_TAJASARUS, _ZEN5_FLAGS)
    assert zen5["cpu_machine"] == "x86_64"
    assert zen5["cpu_model"] == _TAJASARUS
    assert zen5["cpu_level"] == "x86-64-v4"
    assert {"avx512f", "avx512bf16", "avx512vnni", "avxvnni"} <= set(zen5["cpu_isa_features"].split(","))
    assert "amx_tile" not in zen5["cpu_isa_features"]

    zen2 = _components(_SUPER_BEAR, _ZEN2_FLAGS)
    assert zen2["cpu_level"] == "x86-64-v3"
    assert "avx2" in zen2["cpu_isa_features"].split(",")
    assert not any(f.startswith("avx512") for f in zen2["cpu_isa_features"].split(","))


def test_each_fleet_cpu_has_its_own_digest():
    digests = {
        _identity(_components(model, flags)).digest
        for model, flags in (
            (_TAJASARUS, _ZEN5_FLAGS),
            (_PRINCESS_LUNA, _ZEN5_FLAGS),
            (_SUPER_BEAR, _ZEN2_FLAGS),
        )
    }
    assert len(digests) == 3


def test_same_cpu_on_another_box_shares_a_digest():
    # Whitespace in the model name is normalized, as /proc/cpuinfo pads it.
    spaced = _TAJASARUS.replace(" ", "  ")
    assert _identity(_components(spaced, _ZEN5_FLAGS)).digest == _identity(
        _components(_TAJASARUS, _ZEN5_FLAGS)
    ).digest


def test_an_irrelevant_new_flag_keeps_the_digest():
    """A kernel update that reports a new, unrelated CPU flag
    must not discard every CPU measurement."""
    before = _identity(_components(_TAJASARUS, _ZEN5_FLAGS)).digest
    after = _identity(_components(_TAJASARUS, _ZEN5_FLAGS + " user_shstk bus_lock_detect")).digest
    assert after == before


def test_a_lost_isa_feature_changes_the_digest():
    """Hiding AVX-512 (a hypervisor mask, or XCR0 with it disabled) changes
    what the JIT generates, so it must miss."""
    masked = " ".join(f for f in _ZEN5_FLAGS.split() if not f.startswith("avx512"))
    zen5 = _components(_TAJASARUS, _ZEN5_FLAGS)
    hidden = _components(_TAJASARUS, masked)
    assert hidden["cpu_level"] == "x86-64-v3"
    assert _identity(hidden).digest != _identity(zen5).digest


@pytest.mark.parametrize(
    "drop, level",
    [
        ("avx512vl", "x86-64-v3"),
        ("abm", "x86-64-v2"),  # lzcnt: v3 needs it even with AVX2 present
        ("sse4_2", "x86-64"),
    ],
)
def test_level_needs_every_lower_level(drop, level):
    flags = " ".join(f for f in _ZEN5_FLAGS.split() if f != drop)
    assert _components(_TAJASARUS, flags)["cpu_level"] == level


def test_unreadable_host_records_unavailable_not_a_guess():
    components = TI.cpu_identity_components("AMD64", None)
    assert components == {
        "cpu_machine": "x86_64",
        "cpu_model": TI.UNAVAILABLE,
        "cpu_level": TI.UNAVAILABLE,
        "cpu_isa_features": TI.UNAVAILABLE,
    }


def test_macos_sysctl_listing():
    listing = (
        "hw.optional.arm.FEAT_DotProd: 1\n"
        "hw.optional.arm.FEAT_BF16: 0\n"
        "hw.optional.arm.FEAT_FP16: 1\n"
        "hw.optional.arm.AdvSIMD: 1\n"
        "hw.optional.arm.FEAT_I8MM: 1\n"
        "hw.optional.arm64: 1\n"
    )
    components = TI.cpu_identity_components(
        "arm64", ("Apple M2", TI.parse_sysctl_cpu_features(listing))
    )
    assert components["cpu_machine"] == "aarch64"
    assert components["cpu_level"] == "aarch64"
    assert components["cpu_isa_features"] == "dotprod,fp16,i8mm,neon"


def test_linux_aarch64_features():
    text = "processor\t: 0\nFeatures\t: fp asimd evtstrm asimddp bf16 i8mm sve sve2\n"
    model, flags = TI.parse_proc_cpuinfo(text)
    assert model == TI.UNAVAILABLE
    components = TI.cpu_identity_components("aarch64", (model, flags))
    assert components["cpu_isa_features"] == "bf16,dotprod,i8mm,neon,sve,sve2"


def test_this_hosts_cpu_identity_is_read_from_the_machine():
    toolchain = TI.toolchain_identity("x86").toolchain
    facts = TI._host_cpu_facts()
    expected = TI.cpu_identity_components(platform.machine(), facts)
    assert {k: v for k, v in toolchain.items() if k.startswith("cpu_")} == expected
    assert toolchain["cpu_machine"] == TI._normalized_machine(platform.machine())
    if facts is not None:
        # A readable host always yields a feature verdict. The model may still
        # be unavailable: Linux AArch64 reports `CPU implementer`/`CPU part`,
        # not `model name` (see test_linux_aarch64_features).
        assert toolchain["cpu_isa_features"] != TI.UNAVAILABLE
    # Every CPU spelling resolves to the same host identity.
    digests = {TI.toolchain_identity(a).digest for a in ("cpu", "x86", "x86_64", "reference_cpu")}
    assert len(digests) == 1


def test_gpu_families_do_not_carry_the_host_cpu():
    for target in ("nvidia", "rocm"):
        assert not any(k.startswith("cpu_") for k in TI.toolchain_identity(target).toolchain)
