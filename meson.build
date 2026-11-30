# Warning this file is AI generated

project('shader_explorer', 'cpp',
  version : '0.1.0',
  default_options : ['cpp_std=c++26']
)

# -----------------------------------------------------------------------------
# Tooling
# -----------------------------------------------------------------------------
fs       = import('fs')
cmake_mod = import('cmake')
python   = import('python').find_installation(required: true)

mesonp   = find_program('meson', required: true)
ninja    = find_program('ninja', required: true)

cpp      = meson.get_compiler('cpp')
threads  = dependency('threads', required: true)
dl       = dependency('dl', required: true)
fmt_dep  = dependency('fmt', required: true)

strict_cpp_args = []
if not get_option('no_warnings')
  strict_candidate_args = [
    '-ffast-math',
    '-Wall',
    '-Wextra',
  ]
  if not get_option('no_werror')
    strict_candidate_args += ['-Werror']
  endif
  strict_cpp_args = cpp.get_supported_arguments(strict_candidate_args)
  message('shader_explorer strict warning flags enabled: ' + ' '.join(strict_cpp_args))
else
  message('shader_explorer warning flags disabled by -Dno_warnings=true')
endif

source_root = meson.project_source_root()
build_root  = meson.project_build_root()

# -----------------------------------------------------------------------------
# Mesa as a Meson subproject
#
# Assumes you have either:
#   subprojects/mesa.wrap
# or:
#   subprojects/mesa/meson.build
#
# We configure Mesa as a Meson subproject. Do not invoke `ninja` recursively
# from a custom target; that re-enters the same build graph and can corrupt
# Ninja state under parallel builds.
# -----------------------------------------------------------------------------
mesa_sp = subproject('mesa',
  default_options : [
    'vulkan-drivers=amd,broadcom,freedreno,intel,intel_hasvk,panfrost,nouveau',
    'tools=drm-shim,intel',

    # Build Mesa as a headless Vulkan-only stack with no X11/Wayland platforms.
    'platforms=[]',
    'opengl=false',
    'gles1=disabled',
    'gles2=disabled',
    'egl=disabled',
    'glx=disabled',
    'gbm=disabled',
    'llvm=enabled',
    'gallium-drivers=',
    'panfrost-rust=true',
  ]
)

# Meson’s conventional build dir for Meson subprojects is:
#   <top-build>/subprojects/<name>
mesa_build_root  = build_root / 'subprojects' / 'mesa'
mesa_source_root = source_root / 'subprojects' / 'mesa'

if not fs.exists(mesa_source_root / 'meson.build')
  error('Mesa source root is missing at: ' + mesa_source_root)
endif

mesa_ninja_targets = [
  'src/amd/vulkan/libvulkan_radeon.so',
  'src/amd/drm-shim/libamdgpu_noop_drm_shim.so',
  'src/broadcom/vulkan/libvulkan_broadcom.so',
  'src/freedreno/vulkan/libvulkan_freedreno.so',
  'src/freedreno/drm-shim/libfreedreno_noop_drm_shim.so',
  'src/intel/vulkan/libvulkan_intel.so',
  'src/intel/vulkan_hasvk/libvulkan_intel_hasvk.so',
  'src/intel/tools/libintel_noop_drm_shim.so',
  'src/panfrost/vulkan/libvulkan_panfrost.so',
  'src/panfrost/drm-shim/libpanfrost_noop_drm_shim.so',
  'src/nouveau/vulkan/libvulkan_nouveau.so',
  'src/nouveau/drm-shim/libnouveau_noop_drm_shim.so',
]

mesa_artifacts = custom_target(
  'mesa_artifacts',
  output : 'mesa_artifacts.stamp',
  command : [
    python, files('tools/run_and_stamp.py'),
    '@OUTPUT@',
    python, '-c', 'pass',
  ],
  build_by_default : true,
)

# -----------------------------------------------------------------------------
# External Slang build (./slang, prepared by build_slang.sh)
# -----------------------------------------------------------------------------
ci_debug_without_slang = get_option('ci_debug_without_slang')

slang_source_root = source_root / 'slang'
slang_build_root_external = slang_source_root / '__CMake_build_external'
slang_include_root = slang_source_root / 'include'
slang_generated_include_root = slang_build_root_external / 'source' / 'slang' / 'slang-version-header'
slang_lib_root = slang_build_root_external / 'Release' / 'lib'
slang_lz4_lib = slang_build_root_external / 'external' / 'lz4' / 'build' / 'cmake' / 'liblz4.a'
slang_miniz_lib = slang_build_root_external / 'external' / 'miniz' / 'libminiz.a'
slang_cmark_lib = slang_build_root_external / 'external' / 'cmark' / 'src' / 'libcmark-gfm.a'

slang_dep = declare_dependency()
if ci_debug_without_slang
  message('Skipping external Slang validation because -Dci_debug_without_slang=true')
else
  if not fs.exists(slang_include_root / 'slang.h')
    error('Missing external Slang headers at ' + (slang_include_root / 'slang.h') +
      '\nRun ./build_slang.sh before: meson setup build')
  endif
  if not fs.exists(slang_generated_include_root / 'slang-tag-version.h')
    error('Missing generated Slang headers at ' + (slang_generated_include_root / 'slang-tag-version.h') +
      '\nRun ./build_slang.sh before: meson setup build')
  endif
  if not fs.exists(slang_lib_root / 'libslang-compiler.a')
    error('Missing external Slang library at ' + (slang_lib_root / 'libslang-compiler.a') +
      '\nRun ./build_slang.sh before: meson setup build')
  endif
  if not fs.exists(slang_lib_root / 'libcompiler-core.a')
    error('Missing external Slang library at ' + (slang_lib_root / 'libcompiler-core.a') +
      '\nRun ./build_slang.sh before: meson setup build')
  endif
  if not fs.exists(slang_lib_root / 'libcore.a')
    error('Missing external Slang library at ' + (slang_lib_root / 'libcore.a') +
      '\nRun ./build_slang.sh before: meson setup build')
  endif
  if not fs.exists(slang_miniz_lib)
    error('Missing external Slang library at ' + slang_miniz_lib +
      '\nRun ./build_slang.sh before: meson setup build')
  endif
  if not fs.exists(slang_lz4_lib)
    error('Missing external Slang library at ' + slang_lz4_lib +
      '\nRun ./build_slang.sh before: meson setup build')
  endif
  if not fs.exists(slang_cmark_lib)
    error('Missing external Slang library at ' + slang_cmark_lib +
      '\nRun ./build_slang.sh before: meson setup build')
  endif

  slang_dep = declare_dependency(
    compile_args : [
      '-I' + slang_include_root,
      '-I' + slang_generated_include_root,
    ],
    link_args : [
      join_paths(slang_lib_root, 'libcore.a'),
      join_paths(slang_lib_root, 'libslang-compiler.a'),
      join_paths(slang_lib_root, 'libcompiler-core.a'),
      join_paths(slang_lib_root, 'libcore.a'),
      slang_miniz_lib,
      slang_lz4_lib,
      slang_cmark_lib,
    ],
  )
endif

# -----------------------------------------------------------------------------
# CMake subprojects: Vulkan-Headers and Vulkan-Loader
# -----------------------------------------------------------------------------
vulkan_headers_sp = cmake_mod.subproject('vulkan-headers')
if not vulkan_headers_sp.found()
  error('vulkan-headers subproject not found')
endif
vulkan_headers_dep = vulkan_headers_sp.dependency('Vulkan-Headers')

vulkan_headers_version_path = run_command(
  python,
  '-c',
  '''
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
match = next(root.rglob('VulkanHeadersConfigVersion.cmake'), None)
print(match if match else '', end='')
''',
  build_root / 'subprojects' / 'vulkan-headers' / '__CMake_build',
  check : true,
).stdout().strip()
if vulkan_headers_version_path == ''
  error('Failed to resolve VulkanHeadersConfigVersion.cmake from the configured vulkan-headers subproject')
endif

vulkan_loader_headers_prefix = build_root / 'subprojects' / 'vulkan-loader' / 'vulkan-headers-install'
vulkan_headers_package_dir = vulkan_loader_headers_prefix / 'share' / 'cmake' / 'VulkanHeaders'
run_command(
  python,
  '-c',
  '''
import pathlib
import shutil
import sys

package_dir = pathlib.Path(sys.argv[1])
version_path = pathlib.Path(sys.argv[2])
include_dir = pathlib.Path(sys.argv[3])
registry_dir = pathlib.Path(sys.argv[4])
install_prefix = pathlib.Path(sys.argv[5])

if install_prefix.exists():
    shutil.rmtree(install_prefix)

(install_prefix / 'include').mkdir(parents=True, exist_ok=True)
shutil.copytree(include_dir, install_prefix / 'include', dirs_exist_ok=True)
shutil.copytree(registry_dir, install_prefix / 'share' / 'vulkan' / 'registry', dirs_exist_ok=True)
package_dir.mkdir(parents=True, exist_ok=True)

(package_dir / 'VulkanHeadersConfig.cmake').write_text(f"""\
if(NOT TARGET Vulkan::Headers)
  add_library(Vulkan::Headers INTERFACE IMPORTED)
  set_target_properties(Vulkan::Headers PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES \"{install_prefix / 'include'}\"
  )
endif()
""", encoding='utf-8')

shutil.copyfile(version_path, package_dir / 'VulkanHeadersConfigVersion.cmake')
''',
  vulkan_headers_package_dir,
  vulkan_headers_version_path,
  source_root / 'subprojects' / 'vulkan-headers' / 'include',
  source_root / 'subprojects' / 'vulkan-headers' / 'registry',
  vulkan_loader_headers_prefix,
  check : true,
)

vulkan_loader_opts = cmake_mod.subproject_options()
vulkan_loader_opts.add_cmake_defines({
  'VULKAN_HEADERS_INSTALL_DIR': vulkan_loader_headers_prefix,
  'BUILD_WSI_XCB_SUPPORT': false,
  'BUILD_WSI_XLIB_SUPPORT': false,
  'BUILD_WSI_XLIB_XRANDR_SUPPORT': false,
  'BUILD_WSI_WAYLAND_SUPPORT': false,
  'BUILD_WSI_DIRECTFB_SUPPORT': false,
})
vulkan_loader_sp = cmake_mod.subproject('vulkan-loader', options: vulkan_loader_opts)
if not vulkan_loader_sp.found()
  error('vulkan-loader subproject not found')
endif
vulkan_loader_dep = vulkan_loader_sp.dependency('vulkan')

# -----------------------------------------------------------------------------
# CMake subproject: SPIRV-Tools (from wrap), static linkage
# -----------------------------------------------------------------------------
spirv_tools_source_root = source_root / 'subprojects' / 'spirv-tools'
spirv_tools_build_root = build_root / 'subprojects' / 'spirv-tools'
spirv_tools_cmake_build_root = spirv_tools_build_root / '__CMake_build'

spirv_headers_opts = cmake_mod.subproject_options()
spirv_headers_opts.add_cmake_defines({
  'BUILD_TESTING': false,
})
spirv_headers_sp = cmake_mod.subproject('spirv-headers', options: spirv_headers_opts)
if not spirv_headers_sp.found()
  error('spirv-headers subproject not found')
endif

spirv_tools_opts = cmake_mod.subproject_options()
spirv_headers_root = source_root / 'subprojects' / 'spirv-headers'
spirv_headers_include = spirv_headers_root / 'include'
spirv_tools_opts.add_cmake_defines({
  'BUILD_SHARED_LIBS': false,
  'SPIRV_SKIP_TESTS': true,
  'SPIRV_SKIP_EXECUTABLES': true,
  'SPIRV-Headers_SOURCE_DIR': spirv_headers_root,
  'CMAKE_C_FLAGS': '-I' + spirv_headers_include,
  'CMAKE_CXX_FLAGS': '-I' + spirv_headers_include,
})
spirv_tools_sp = cmake_mod.subproject('spirv-tools', options: spirv_tools_opts)

spirv_tools_dep = disabler()
spirv_tools_opt_dep = disabler()

if spirv_tools_sp.found()
  spirv_tools_targets = spirv_tools_sp.target_list()
  message('SPIRV-Tools: CMake targets: ' + ', '.join(spirv_tools_targets))

  spirv_tools_dep = spirv_tools_sp.dependency('SPIRV-Tools-static')
  spirv_tools_opt_dep = spirv_tools_sp.dependency('SPIRV-Tools-opt')
endif

if not fs.exists(spirv_tools_source_root / 'CMakeLists.txt')
  error('spirv-tools source root is missing at: ' + spirv_tools_source_root)
endif

run_command(
  python,
  '-c',
  '''
import pathlib
import shutil
import subprocess
import sys

spirv_tools_src = pathlib.Path(sys.argv[1])
spirv_headers_inc = pathlib.Path(sys.argv[2])
spirv_tools_build = pathlib.Path(sys.argv[3])
spirv_tools_cmake_build = pathlib.Path(sys.argv[4])

spirv_tools_build.mkdir(parents=True, exist_ok=True)
spirv_tools_cmake_build.mkdir(parents=True, exist_ok=True)

generated_pairs = [
    ('core_tables_body.inc', 'core_tables_body.inc'),
    ('core_tables_header.inc', 'core_tables_header.inc'),
    ('generators.inc', 'generators.inc'),
    ('build-version.inc', 'build-version.inc'),
]

ggt_cmd = [
    sys.executable,
    str(spirv_tools_src / 'utils' / 'ggt.py'),
    '--core-tables-body-output=' + str(spirv_tools_cmake_build / 'core_tables_body.inc'),
    '--core-tables-header-output=' + str(spirv_tools_cmake_build / 'core_tables_header.inc'),
    '--spirv-core-grammar=' + str(spirv_headers_inc / 'spirv' / 'unified1' / 'spirv.core.grammar.json'),
]
for grammar in [
    'extinst.glsl.std.450.grammar.json',
    'extinst.opencl.std.100.grammar.json',
    'extinst.spv-amd-shader-explicit-vertex-parameter.grammar.json',
    'extinst.spv-amd-shader-trinary-minmax.grammar.json',
    'extinst.spv-amd-gcn-shader.grammar.json',
    'extinst.spv-amd-shader-ballot.grammar.json',
    'extinst.debuginfo.grammar.json',
    'extinst.nonsemantic.clspvreflection.grammar.json',
    'extinst.nonsemantic.vkspreflection.grammar.json',
    'extinst.arm.motion-engine.100.grammar.json',
    'extinst.nonsemantic.graph.debuginfo.grammar.json',
    'extinst.arm.experimental-ml-operations.grammar.json',
    'extinst.nonsemantic.debugprintf.grammar.json',
]:
    ggt_cmd.append('--extinst=,' + str(spirv_headers_inc / 'spirv' / 'unified1' / grammar))
ggt_cmd.append('--extinst=CLDEBUG100_,' + str(spirv_headers_inc / 'spirv' / 'unified1' / 'extinst.opencl.debuginfo.100.grammar.json'))
ggt_cmd.append('--extinst=SHDEBUG100_,' + str(spirv_headers_inc / 'spirv' / 'unified1' / 'extinst.nonsemantic.shader.debuginfo.100.grammar.json'))
ggt_cmd.append('--extinst=TOSA_,' + str(spirv_headers_inc / 'spirv' / 'unified1' / 'extinst.tosa.001000.1.grammar.json'))
subprocess.run(ggt_cmd, check=True)

for grammar_name, output_name in [
    ('extinst.debuginfo.grammar.json', 'DebugInfo.h'),
    ('extinst.opencl.debuginfo.100.grammar.json', 'OpenCLDebugInfo100.h'),
]:
    subprocess.run([
        sys.executable,
        str(spirv_tools_src / 'utils' / 'generate_language_headers.py'),
        '--extinst-grammar=' + str(spirv_headers_inc / 'spirv' / 'unified1' / grammar_name),
        '--extinst-output-path=' + str(spirv_tools_cmake_build / output_name),
    ], check=True)

subprocess.run([
    sys.executable,
    str(spirv_tools_src / 'utils' / 'generate_registry_tables.py'),
    '--xml=' + str(spirv_headers_inc / 'spirv' / 'spir-v.xml'),
    '--generator-output=' + str(spirv_tools_cmake_build / 'generators.inc'),
], check=True)

subprocess.run([
    sys.executable,
    str(spirv_tools_src / 'utils' / 'update_build_version.py'),
    str(spirv_tools_src / 'CHANGES'),
    str(spirv_tools_cmake_build / 'build-version.inc'),
], check=True)

for src_name, dst_name in generated_pairs:
    shutil.copyfile(spirv_tools_cmake_build / src_name, spirv_tools_build / dst_name)
''',
  spirv_tools_source_root,
  spirv_headers_include,
  spirv_tools_build_root,
  spirv_tools_cmake_build_root,
  check : true,
)

if not spirv_tools_dep.found()
  error('SPIRV-Tools static dependency not found in spirv-tools subproject')
endif
if not spirv_tools_opt_dep.found()
  error('SPIRV-Tools-opt static dependency not found in spirv-tools subproject')
endif

# -----------------------------------------------------------------------------
# CMake subproject: glslang (from wrap)
# -----------------------------------------------------------------------------
glslang_opts = cmake_mod.subproject_options()
glslang_opts.add_cmake_defines({
  'BUILD_SHARED_LIBS': false,
  'CMAKE_BUILD_TYPE': 'Release',
  'ENABLE_OPT': 0,
})
glslang_sp = cmake_mod.subproject('glslang', options: glslang_opts)

# --- glslang ---
glslang_dep = disabler()
glslang_link_with = []

if glslang_sp.found()
  glslang_targets = glslang_sp.target_list()
  message('glslang: CMake targets: ' + ', '.join(glslang_targets))

  if 'glslang' in glslang_targets
    glslang_dep = glslang_sp.dependency('glslang')  # no required: kwarg here
  else
    glslang_target_name = 'glslang'
    if glslang_target_name in glslang_targets
      glslang_link_with += glslang_sp.target(glslang_target_name)
    endif
  endif

  foreach t : ['glslang-default-resource-limits', 'SPIRV', 'OSDependent', 'MachineIndependent', 'GenericCodeGen']
    if t in glslang_targets
      glslang_link_with += glslang_sp.target(t)
    endif
  endforeach
endif

deps = [
  vulkan_headers_dep,
  vulkan_loader_dep,
  threads,
  dl,
  fmt_dep,
  slang_dep,
  spirv_tools_dep,
  spirv_tools_opt_dep,
]

if glslang_dep.found()
  deps += glslang_dep
endif

spirv_headers_inc = include_directories('subprojects/spirv-headers/include')

# -----------------------------------------------------------------------------
# Final executable
# -----------------------------------------------------------------------------
if not ci_debug_without_slang
  executable(
    'shader_explorer',
    files(
      'src/main.cpp',
      'src/vulkan_runtime.cpp',
    ),
    cpp_args : [
      '-DSHADER_EXPLORER_VERSION="' + meson.project_version() + '"',
      '-DSHADER_EXPLORER_INSTALL_LIBDIR="' + get_option('libdir') + '"',
      '-DSHADER_EXPLORER_INSTALL_VULKAN_ICD_DIR="' + join_paths(get_option('datadir'), 'vulkan', 'icd.d') + '"',
    ] + strict_cpp_args,
    include_directories : spirv_headers_inc,
    dependencies : deps,
    link_with : glslang_link_with,
    link_depends : [mesa_artifacts],
    build_by_default : true,
    install_rpath : '$ORIGIN/../' + get_option('libdir'),
    install : true,
    install_dir : get_option('bindir'),
  )
endif

# Mesa installs ICD manifests with absolute library_path entries. This project
# wants the installed tree to remain relocatable, but the fix must stay in the
# top-level build rather than patching Mesa's subproject files, so rewrite only
# the installed ICD manifests after `ninja -C build install`.
meson.add_install_script(
  find_program('python3'),
  files('tools/relocate_icd_manifests.py'),
  join_paths(get_option('prefix'), get_option('libdir')),
  join_paths(get_option('prefix'), get_option('datadir'), 'vulkan', 'icd.d'),
)
