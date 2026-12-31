# SPDX-License-Identifier: GPL-2.0-or-later

# Only the two libraries that Colosseum's checks and simulations load, without the rest of Blender or its libraries.
# atlas_deps/setup.py uses it. The app builds the same two from intern/CMakeLists.txt.
cmake_minimum_required(VERSION 3.20)
project(colosseum_headless CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_INSTALL_PREFIX_WITH_CONFIG ".")       # both have install rules that belong to the app
get_filename_component(TOP "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

foreach(name atlas_mcu atlas_physics)
  add_subdirectory(${TOP}/intern/${name} ${name})
  foreach(kind RUNTIME LIBRARY)
    set_target_properties(${name} PROPERTIES ${kind}_OUTPUT_DIRECTORY "$<1:${TOP}/build/lib>")
  endforeach()
endforeach()
