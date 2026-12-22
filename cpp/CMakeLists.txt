cmake_minimum_required(VERSION 3.16)
project(localization_control_lab_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Eigen3 REQUIRED)

add_executable(ekf_check main_check.cpp ekf.cpp)
target_link_libraries(ekf_check PRIVATE Eigen3::Eigen)
