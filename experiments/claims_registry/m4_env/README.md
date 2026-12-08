Pip constraints for the Market 4 correction-eval workflow: the exact package set installed on a CI runner for
CIRISAgent `81e9bf261f813dc1da85309aea2758a0f1d8ef55` (Python 3.12.15), captured by `pip freeze --exclude-editable`
in RATCHET run 39865475315 (job smoke4-g1, attested with the raw log). A frozen run passes this file by raw URL and
sha256 (`constraints_url`, `constraints_sha256`), so a rerun installs the same versions.

`constraints-cirisagent-v2.16.4-6e2b259e.txt`: the same capture for CIRISAgent v2.16.4-stable (`6e2b259eb276`,
ciris-server 0.5.234, ciris-client 0.5.231), RATCHET run 39975512932 (job smoke4-g1).

`constraints-cirisagent-v2.20.0-f0a07995.txt`: the same capture for CIRISAgent v2.20.0-stable (`f0a079953da5`,
ciris-server 0.5.245, ciris-client 0.5.240; Python 3.12.16), 131 packages, RATCHET run 42889080852 (job smoke5-obj,
harness `f8c8da03`). The file's digest is attested by all seven jobs of that run (identical installs).

`constraints-cirisagent-v2.21.0-d4b2313b.txt`: the same capture for CIRISAgent v2.21.0-stable (`d4b2313bb77f`,
ciris-server 0.5.246, ciris-client 0.5.240; Python 3.12.16), 131 packages, RATCHET run 43450895582 (job smoke6-obj,
harness `market4/on-v2210` `79d47b56`). sha256 `a391505ea7c864024c98a4422dae42df721a9f15c0bb56778783a6339bce27cc`. One job only, so the digest is attested once.

`constraints-cirisagent-v2.24.1-baeca7ae.txt`: the same capture for CIRISAgent v2.24.1-stable (`baeca7ae46c3`,
ciris-server 0.5.255, ciris-client 0.5.244; Python 3.12.3 in the lane image), 123 packages, RATCHET run 46467215666
(lane 1, harness `market4/on-2241` `bda340ade`); identical in all five jobs. sha256
`9314cd4c0242451545d87d6b3342c4113024e657c4d22fe615ded06814864c94`.

`constraints-cirisagent-v2.24.2-b173f09b.txt`: the same capture for CIRISAgent v2.24.2-stable (`b173f09ba81b`; Python
3.12.3 in the lane image), 123 packages, RATCHET run 46568084811 (lane 1, harness `market4/on-2242` `893690ed4`); identical
in both jobs. It differs from v2.24.1 only in hypothesis (6.170.27). sha256
`4a39dcf06a69001e3f2efad696ed6e87d1b2cb7761cba120275b644e97f7bdb7`.


`constraints-cirisagent-v3.0.0-5d98b379.txt`: the same capture for CIRISAgent v3.0.0-stable (`5d98b3799d90`; engine paths
identical to `96c141613`), 127 packages (ciris-server 0.6.2, ciris-client 0.6.0, ciris-holon 0.1.0), RATCHET pre-step run
47754303103 (harness `market4/on-3.0.0` `66dcd013a`); identical in all 239 episodes. sha256
`9ffdeeea7538fa3feaee55b3270a62afe9d0d7e0d14e37bf3b3b37aa31834376`.

`constraints-cirisagent-v3.0.1-80d8e766.txt`: the same capture for CIRISAgent v3.0.1-stable (`80d8e7668391`), 127 packages
(ciris-server 0.6.5, ciris-client 0.6.4, ciris-holon 0.1.0), RATCHET mock-pair run 47999260894 (harness
`market4/on-3.0.1` `bce1ad32b`); identical in both episodes. It differs from v3.0.0 in ciris-server, ciris-client,
hypothesis (6.170.33) and uvicorn (0.56.0). sha256 `4444db73bef76fe27c262ccf06ecb2c134c0bbc61a1ef18381e3b3005a9af91a`.
