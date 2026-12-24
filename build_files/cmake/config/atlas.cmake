# Atlas: the light Blender build plus what a CAD and electronics editor needs.
#   cmake -C build_files/cmake/config/atlas.cmake ...

include("${CMAKE_CURRENT_LIST_DIR}/blender_lite.cmake")

set(WITH_ASSERT_RELEASE     OFF CACHE BOOL "" FORCE)
set(WITH_BUILDINFO           ON CACHE BOOL "" FORCE)
set(WITH_DRACO               ON CACHE BOOL "" FORCE)
set(WITH_GMP                 ON CACHE BOOL "" FORCE)
set(WITH_INPUT_IME           ON CACHE BOOL "" FORCE)
set(WITH_INPUT_NDOF          ON CACHE BOOL "" FORCE)
set(WITH_INTERNATIONAL       ON CACHE BOOL "" FORCE)
set(WITH_IO_PLY              ON CACHE BOOL "" FORCE)
set(WITH_IO_STL              ON CACHE BOOL "" FORCE)
set(WITH_IO_WAVEFRONT_OBJ    ON CACHE BOOL "" FORCE)
set(WITH_MANIFOLD            ON CACHE BOOL "" FORCE)
set(WITH_PUGIXML             ON CACHE BOOL "" FORCE)
set(WITH_PYTHON_INSTALL      ON CACHE BOOL "" FORCE)
set(WITH_PYTHON_NUMPY        ON CACHE BOOL "" FORCE)
