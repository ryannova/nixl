# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

mpi_rt_sources = [
  'mpi_rt.cpp',
  'mpi_rt.h',
]

mpi_rt_lib = static_library('mpi_rt',
  mpi_rt_sources,
  include_directories: inc_dir,
  dependencies: [mpi_dep],
  install: true,
)
