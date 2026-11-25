# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

gtest_dep = dependency('gtest',
                       main: true,
                       required: false)

if gtest_dep.found()
  m2n_test_deps = [
    openmp_dep,
    gflags_dep,
    nixl_lib,
    tomlplusplus_dep,
    asio_dep,
    dependency('threads', required: true),
    dependency('dl', required: true),
    gtest_dep,
  ]
  if cuda_available
    m2n_test_deps += [cuda_dep]
  elif rocm_available
    m2n_test_deps += [rocm_dep]
  endif

  m2n_unit_tests = executable(
    'nixlbench_m2n_tests',
    ['m2n_unit_test.cpp'],
    include_directories: inc_dir,
    link_with: [utils_lib, runtime_lib],
    dependencies: m2n_test_deps,
    install: true,
  )
  test('nixlbench_m2n_tests', m2n_unit_tests,
       timeout: 120,
       suite: 'nixlbench')

  if raw_cli_available and get_option('buildtype') != 'release'
    nixlbench_tests = executable(
      'nixlbench_tests',
      ['raw_cli_test.cpp', 'posix_integration_test.cpp'],
      include_directories: inc_dir,
      link_with: [utils_lib, nixlbench_runtimes],
      dependencies: deps + [gtest_dep],
      install: true,
    )

    nixlbench_test_env = environment()
    nixlbench_test_env.set('NIXLBENCH_BINARY', nixlbench_target.full_path())
    nixlbench_test_env.set('NIXL_PLUGIN_DIR', join_paths(nixl_lib_path, 'plugins'))
    test('nixlbench_tests', nixlbench_tests,
         env: nixlbench_test_env,
         timeout: 180,
         suite: 'nixlbench')
  endif
else
  message('GoogleTest not found. Skipping NIXLBench tests.')
endif
