# CMake generated Testfile for 
# Source directory: D:/Project Neuro Snake
# Build directory: D:/Project Neuro Snake/build-mpi
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test(model_parity "D:/Project Neuro Snake/build-mpi/parity_test.exe" "D:/Project Neuro Snake/snake_cpp_models")
set_tests_properties(model_parity PROPERTIES  _BACKTRACE_TRIPLES "D:/Project Neuro Snake/CMakeLists.txt;8;add_test;D:/Project Neuro Snake/CMakeLists.txt;0;")
add_test(game_rules "D:/Project Neuro Snake/build-mpi/game_test.exe" "D:/Project Neuro Snake/tests/game_fixtures.json")
set_tests_properties(game_rules PROPERTIES  _BACKTRACE_TRIPLES "D:/Project Neuro Snake/CMakeLists.txt;11;add_test;D:/Project Neuro Snake/CMakeLists.txt;0;")
add_test(openmp_parity "D:/Project Neuro Snake/build-mpi/openmp_test.exe" "D:/Project Neuro Snake/snake_cpp_models")
set_tests_properties(openmp_parity PROPERTIES  _BACKTRACE_TRIPLES "D:/Project Neuro Snake/CMakeLists.txt;22;add_test;D:/Project Neuro Snake/CMakeLists.txt;0;")
add_test(mpi_game_parity "C:/Program Files/Microsoft MPI/Bin/mpiexec.exe" "-n" "4" "D:/Project Neuro Snake/build-mpi/snake_mpi.exe" "D:/Project Neuro Snake/snake_cpp_models" "--verify")
set_tests_properties(mpi_game_parity PROPERTIES  PROCESSORS "4" TIMEOUT "60" _BACKTRACE_TRIPLES "D:/Project Neuro Snake/CMakeLists.txt;31;add_test;D:/Project Neuro Snake/CMakeLists.txt;0;")
add_test(online_learning "D:/Project Neuro Snake/build-mpi/learning_test.exe" "D:/Project Neuro Snake/build-mpi")
set_tests_properties(online_learning PROPERTIES  _BACKTRACE_TRIPLES "D:/Project Neuro Snake/CMakeLists.txt;44;add_test;D:/Project Neuro Snake/CMakeLists.txt;0;")
