# SPDX-License-Identifier: GPL-2.0-or-later

# Runs the compiled program of an Arduino, for simulating it together with the circuit and the mechanics.
add_library(atlas_mcu SHARED avr.cpp)
set_target_properties(atlas_mcu PROPERTIES PREFIX "" FOLDER "Atlas")

install(TARGETS atlas_mcu
  RUNTIME DESTINATION ${CMAKE_INSTALL_PREFIX_WITH_CONFIG}/${BLENDER_VERSION}
  LIBRARY DESTINATION ${CMAKE_INSTALL_PREFIX_WITH_CONFIG}/${BLENDER_VERSION}
)
