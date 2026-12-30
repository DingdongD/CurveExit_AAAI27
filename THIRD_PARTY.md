# Third-Party Attribution and Availability

The repository MIT license covers original project software, not external
packages or paper assets. Do not remove legal
attribution as part of anonymization.

## Included Dependencies and Notices

- NumPy, PyTorch, pybind11, setuptools, Ninja and pytest are installed from
  their package providers, not vendored here; their respective licenses apply.
- Eight selected UI icons are from `lucide-static@1.91.0`. The unmodified
  ISC license and attribution are retained at `docs/demo/icons/LICENSE`.
- Three.js 0.187.0 (including OrbitControls) is bundled in
  `docs/demo/vendor/three/` with the unmodified MIT license.
- The appendix PDF and figures in `paper/` are research materials,
  not software relicensed as MIT.
- Bibliographic authors and public citations in the paper are retained:
  removing research attribution is not personal-data sanitization.

## Not Redistributed

The previous anonymous package contained external QuickFPS CUDA, NS-FPS,
and PointNet2 batch source trees without their accompanying license files.
They are deliberately **not** copied into this release. A similarly named
upstream project or a different PointNet2 implementation's license is not
evidence that these exact local derivatives can be redistributed.

In particular, the local PointNet2 batch source had an original copyright
and all-rights-reserved notice which the stripped anonymous package omitted.
The release does not use the package's stripped copies to evade that notice.

| Adapter | Status in this core release |
| --- | --- |
| Official QuickFPS CUDA (`quickfps_cuda`) | External extension not shipped; unavailable without a separately licensed installation |
| NS-FPS (`nsfps_cpu`) | External extension not shipped |
| PointNet2 CUDA (`vanilla_cuda`, `vanilla_quant_cuda`) | External extension not shipped |
| QuickFPS CPU (`quickfps_cpu`) | Adapter present; needs optional `fpsample` for its documented default path |
| FractalCloud / FlashFPS | Research adapters present; some paths require optional native partition/leaf samplers not built by the core setup |
| PNNPU-inspired / octree / Python curve paths | Research implementations/adapters present; not substituted for official implementations in the default benchmark |

Install optional baselines only after verifying the relevant upstream
license and build contract. The default benchmark and browser traces use
the native core and a Python vanilla/random reference, and do not depend
on any withheld extension. Restoring external baseline support should be a
separate reviewed change with exact upstream revisions and retained notices.
