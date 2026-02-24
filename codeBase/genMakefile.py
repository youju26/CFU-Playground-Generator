def genMakefile(include_model: str) -> str:
    template = r'''# GENERATED CODE
    
#!/bin/env python
# Copyright 2020 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# This variable lists symbols to define to the C preprocessor
export DEFINES :=

# Uncomment this line to use software defined CFU functions in software_cfu.cc
#DEFINES += CFU_SOFTWARE_DEFINED

# Uncomment this line to skip debug code (large effect on performance)
DEFINES += NDEBUG

# Uncomment this line to skip individual profiling output (has minor effect on performance).
#DEFINES += NPROFILE

# Uncomment to include specified model in built binary
DEFINES += {include_model}

# Uncomment to include all TFLM examples (pdti8, micro_speech, magic_wand)
#DEFINES += INCLUDE_ALL_TFLM_EXAMPLES

# Uncomment this line to include the ASCII animated donut demo.
DEFINES += DONUT_DEMO

# Profiling options
#DEFINES += SHOW_MEMORY_USE
#DEFINES += SHOW_CONV_PARAMS
#DEFINES += SHOW_CONV_PERF #Adds a few cycles of overhead

# Show CSR Counters
export EXTRA_LITEX_ARGS="--cpu-variant=perf+cfu" "--sys-clk-freq=50e6"

# Ignore Timing Warnings
#export IGNORE_TIMING=1

# Target Digilent Arty
export TARGET = digilent_arty

# Use Vivado Toolchain
export USE_VIVADO = 1

include ../proj.mk
'''

    return template.format(include_model=include_model)