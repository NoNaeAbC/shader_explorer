
# Shader Explorer

Compile glsl and slang compute shaders to assembly

## Toolchain

The build pins Mesa 26.3.1, Slang v2026.23, glslang 16.6.0, SPIRV-Tools
v2026.4, and Vulkan Headers and Loader v1.4.369. SPIRV-Headers uses the
same grammar revision as Slang. [Mesa 26.3.1 release notes](https://docs.mesa3d.org/relnotes/26.3.1.html),
[Slang v2026.23](https://github.com/shader-slang/slang/releases/tag/v2026.23),
[glslang 16.6.0](https://github.com/KhronosGroup/glslang/releases/tag/16.6.0),
[SPIRV-Tools v2026.4](https://github.com/KhronosGroup/SPIRV-Tools/releases/tag/v2026.4).

Ubuntu 24.04 CI uses LLVM 23.1 and SPIRV-LLVM-Translator v23.1.3. The release
archive bundles the LLVM library used by RADV to disassemble AMD shaders.
[LLVM Ubuntu packages](https://apt.llvm.org/),
[SPIRV-LLVM-Translator v23.1.3](https://github.com/KhronosGroup/SPIRV-LLVM-Translator/releases/tag/v23.1.3).

## Build And Install

Meson is unable to use `import('cmake')` with Slang, so `./build_slang.sh` exists to build Slang before configuring this project.

```sh
$ ./build_slang.sh
$ meson setup build --prefix "$PWD/install"
$ ninja -C build
$ ninja -C build install
```

The supported runtime entry point is `install/bin/shader_explorer`. It uses the installed Mesa layout under the configured prefix and reads Vulkan ICD JSON files from `install/share/vulkan/icd.d` and shim libraries from `install/lib64`.

## Example Usage

```sh
$ install/bin/shader_explorer --gpu intel-tgl test_shader/complex_compute.slang
```

## CLI

```text
shader_explorer [--version] [--gpu <key>] [--lang <auto|slang|glsl>]
                [--target <info|spirv|final_nir|asm>]
                [--binding-model <classic|push_descriptor|descriptor_buffer|descriptor_heap>]
                [--spirv-target <max|1.0|1.1|1.2|1.3|1.4|1.5|1.6>]
                [--subgroup-size <n>] [--require-full-subgroups]
                [--brw] [--kraid]
                [--no-color] [--output <-|file>] [--list-gpus]
                <shader.slang|shader.glsl>
```

Notable options:

- `--version` prints the program version and exits.
- `--list-gpus` prints the available GPU presets.
- `--gpu <key>` selects the target GPU preset. There is no automatic GPU selection.
- `--binding-model descriptor_heap` selects `VK_EXT_descriptor_heap`; shaders using
  `SPV_EXT_descriptor_heap` select it automatically.
- `--brw` selects the BRW compiler on Intel ANV. By default, Mesa selects the
  compiler for the GPU.
- `--kraid` selects the experimental Panfrost Kraid compiler on Valhall and newer GPUs.
- `--no-color` disables ANSI color in text output.
- `--output <path>` writes output to a file; color is disabled automatically for file output.

Use `--target info` to check shader capabilities for the selected preset. The
runtime enables Arm shader core built-ins, Intel integer functions, EXT
cooperative matrix operations, and dynamic texture offsets when the shader
requests them and the ICD supports the corresponding features. Arm shader core
built-ins require Valhall or newer PanVK hardware. On Bifrost presets such as
`arm-g52`, PanVK now reports Vulkan 1.3. Mali G68 has a Panfrost OpenGL driver
in Mesa 26.3 and no PanVK target. [Mesa 26.3 feature notes](https://docs.mesa3d.org/relnotes/26.3.0.html#new-features),
[Panfrost support table](https://docs.mesa3d.org/drivers/panfrost.html).

Available GPUs:
```
  amd-bonaire - AMD RADV (bonaire)
  amd-gfx1201 - AMD RADV (gfx1201)
  amd-navi10 - AMD RADV (navi10)
  amd-navi21 - AMD RADV (navi21)
  amd-navi31 - AMD RADV (navi31)
  amd-navi33 - AMD RADV (navi33)
  amd-pitcairn - AMD RADV (pitcairn)
  amd-polaris10 - AMD RADV (polaris10)
  amd-polaris12 - AMD RADV (polaris12)
  amd-raphael_mendocino - AMD RADV (raphael_mendocino)
  amd-raven - AMD RADV (raven)
  amd-raven2 - AMD RADV (raven2)
  amd-renoir - AMD RADV (renoir)
  amd-stoney - AMD RADV (stoney)
  amd-strix1 - AMD RADV (strix1)
  amd-vangogh - AMD RADV (vangogh)
  amd-vega10 - AMD RADV (vega10)
  amd-vega20 - AMD RADV (vega20)
  arm-g1-premium - Panfrost PanVK (G1-Premium) variant 4
  arm-g1-pro - Panfrost PanVK (G1-Pro) variant 4
  arm-g1-pro-v1 - Panfrost PanVK (G1-Pro) variant 1
  arm-g1-ultra - Panfrost PanVK (G1-Ultra) variant 4
  arm-g31 - Panfrost PanVK (G31)
  arm-g310 - Panfrost PanVK (G310)
  arm-g51 - Panfrost PanVK (G51)
  arm-g52 - Panfrost PanVK (G52)
  arm-g610 - Panfrost PanVK (G610)
  arm-g615 - Panfrost PanVK (G615) variant 4
  arm-g715 - Panfrost PanVK (G715) variant 4
  arm-g72 - Panfrost PanVK (G72)
  arm-g720 - Panfrost PanVK (G720) variant 4
  arm-g725 - Panfrost PanVK (G725) variant 4
  arm-g76 - Panfrost PanVK (G76)
  broadcom-v3d42 - Broadcom V3DV (V3D 4.2, Raspberry Pi 4)
  broadcom-v3d71 - Broadcom V3DV (V3D 7.1, Raspberry Pi 5)
  intel-adl - Intel ANV (adl)
  intel-aml - Intel ANV (aml)
  intel-arl - Intel ANV (arl)
  intel-bdw - Intel ANV (bdw)
  intel-bmg - Intel ANV (bmg)
  intel-bxt - Intel ANV (bxt)
  intel-byt - Intel ANV (byt)
  intel-cfl - Intel ANV (cfl)
  intel-chv - Intel ANV (chv)
  intel-cml - Intel ANV (cml)
  intel-dg1 - Intel ANV (dg1)
  intel-dg2 - Intel ANV (dg2)
  intel-ehl - Intel ANV (ehl)
  intel-glk - Intel ANV (glk)
  intel-hsw - Intel ANV (hsw)
  intel-icl - Intel ANV (icl)
  intel-ivb - Intel ANV (ivb)
  intel-jsl - Intel ANV (jsl)
  intel-kbl - Intel ANV (kbl)
  intel-lnl - Intel ANV (lnl)
  intel-mtl - Intel ANV (mtl)
  intel-nvl-h - Intel ANV (NVL-H)
  intel-nvl-hx - Intel ANV (NVL-HX)
  intel-nvl-s - Intel ANV (NVL-S)
  intel-nvl-u - Intel ANV (NVL-U)
  intel-ptl - Intel ANV (ptl)
  intel-rkl - Intel ANV (rkl)
  intel-rpl - Intel ANV (rpl)
  intel-sg1 - Intel ANV (sg1)
  intel-skl - Intel ANV (skl)
  intel-tgl - Intel ANV (tgl)
  intel-wcl - Intel ANV (Wildcat Lake)
  intel-whl - Intel ANV (whl)
  nvidia-ad102 - Nouveau NVK (AD102, GeForce RTX 4090, chipset 192)
  nvidia-ga102 - Nouveau NVK (GA102, GeForce RTX 3090, chipset 172)
  nvidia-gb202 - Nouveau NVK (GB202, GeForce RTX 5090, chipset 1b0)
  nvidia-gk104 - Nouveau NVK (GK104, GeForce GTX 680, chipset e4)
  nvidia-gk110 - Nouveau NVK (GK110, GeForce GTX 780, chipset f0)
  nvidia-gm107 - Nouveau NVK (GM107, GeForce GTX 750, chipset 117)
  nvidia-gm204 - Nouveau NVK (GM204, GeForce GTX 980, chipset 124)
  nvidia-gp104 - Nouveau NVK (GP104, GeForce GTX 1080, chipset 134)
  nvidia-gv100 - Nouveau NVK (GV100, TITAN V, chipset 140)
  nvidia-tu102 - Nouveau NVK (TU102, GeForce RTX 2080, chipset 162)
  qualcomm-610 - Freedreno Turnip (A610)
  qualcomm-618 - Freedreno Turnip (A618)
  qualcomm-630 - Freedreno Turnip (A630)
  qualcomm-650 - Freedreno Turnip (A650)
  qualcomm-660 - Freedreno Turnip (A660)
  qualcomm-702 - Freedreno Turnip (A702)
  qualcomm-710 - Freedreno Turnip (A710)
  qualcomm-720 - Freedreno Turnip (A720)
  qualcomm-722 - Freedreno Turnip (A722)
  qualcomm-730 - Freedreno Turnip (A730)
  qualcomm-735 - Freedreno Turnip (A735)
  qualcomm-740 - Freedreno Turnip (A740)
  qualcomm-750 - Freedreno Turnip (A750)
  qualcomm-753 - Freedreno Turnip (A753)
  qualcomm-810 - Freedreno Turnip (A810)
  qualcomm-830 - Freedreno Turnip (A830)
  qualcomm-840 - Freedreno Turnip (A840, three slices)
  qualcomm-840-2slice - Freedreno Turnip (A840, two slices)
  qualcomm-x2-85 - Freedreno Turnip (Adreno X2-85, three slices)
```
