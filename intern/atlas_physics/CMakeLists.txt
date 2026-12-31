# SPDX-License-Identifier: GPL-2.0-or-later

# Bullet as a library of its own, so the app and the assistant's process (which runs without Blender) both load it.
file(GLOB_RECURSE SRC CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/../../extern/bullet2/src/LinearMath/*.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../extern/bullet2/src/BulletCollision/*.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../extern/bullet2/src/BulletDynamics/*.cpp
)

add_library(atlas_physics SHARED physics.cpp ${SRC})
target_include_directories(atlas_physics PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../extern/bullet2/src)
target_compile_definitions(atlas_physics PRIVATE BT_USE_DOUBLE_PRECISION)
set_target_properties(atlas_physics PROPERTIES PREFIX "" FOLDER "Atlas")
if(MSVC)
  target_compile_options(atlas_physics PRIVATE /W0)
else()
  target_compile_options(atlas_physics PRIVATE -w)
endif()

install(TARGETS atlas_physics
  RUNTIME DESTINATION ${CMAKE_INSTALL_PREFIX_WITH_CONFIG}/${BLENDER_VERSION}
  LIBRARY DESTINATION ${CMAKE_INSTALL_PREFIX_WITH_CONFIG}/${BLENDER_VERSION}
)
