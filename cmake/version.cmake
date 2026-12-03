# Genera version.hpp en cada compilacion con la version del proyecto y el commit de git.
# Se invoca con: cmake -DOVS_VERSION=.. -DSRC=.. -DOUT=.. -P version.cmake
# Solo reescribe el archivo si cambia, para no recompilar de mas.

set(OVS_GIT_COMMIT "unknown")
set(OVS_GIT_DIRTY "")
find_package(Git QUIET)
if(GIT_FOUND)
  execute_process(COMMAND "${GIT_EXECUTABLE}" rev-parse --short HEAD
                  WORKING_DIRECTORY "${SRC}" OUTPUT_VARIABLE _commit
                  OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE _rc)
  if(_rc EQUAL 0)
    set(OVS_GIT_COMMIT "${_commit}")
    execute_process(COMMAND "${GIT_EXECUTABLE}" status --porcelain --untracked-files=no
                    WORKING_DIRECTORY "${SRC}" OUTPUT_VARIABLE _status ERROR_QUIET)
    if(NOT _status STREQUAL "")
      set(OVS_GIT_DIRTY "-dirty")
    endif()
  endif()
endif()

set(_content "#pragma once
// Generado por cmake/version.cmake: no editar.
#define OVS_VERSION \"${OVS_VERSION}\"
#define OVS_GIT_COMMIT \"${OVS_GIT_COMMIT}${OVS_GIT_DIRTY}\"
")

if(EXISTS "${OUT}")
  file(READ "${OUT}" _old)
endif()
if(NOT _old STREQUAL _content)
  file(WRITE "${OUT}" "${_content}")
endif()
