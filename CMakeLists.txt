cmake_minimum_required(VERSION 3.11...3.23)
set(CMAKE_BUILD_TYPE "Release")

project(
    SPP_MVM_ASSIGNMENT
    VERSION 1
    DESCRIPTION "An assignment on optimizing MvM"
    LANGUAGES CXX)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/lib) # Set libs dir to /build/lib

# Find OpenMP package
find_package(OpenMP REQUIRED)
if(OpenMP_FOUND)
    message(STATUS "OpenMP found")
endif()

add_subdirectory(src)
add_subdirectory(tester)
