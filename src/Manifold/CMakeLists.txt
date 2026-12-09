# Add this directory for internal users.
include_directories(.)

set(PWD ${CMAKE_CURRENT_SOURCE_DIR})
set(manifold_sources ${PWD}/RL.cpp  ${PWD}/TGraph.cpp ${PWD}/Optimizer.cpp                      
                     ${PWD}/Scheduler.cpp 

PARENT_SCOPE )

add_compile_options(-Wunused -Wextra -Wcast-qual -Wno-unused-variable -Wunused-parameter)
