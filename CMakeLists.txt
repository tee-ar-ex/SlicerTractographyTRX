cmake_minimum_required(VERSION 3.16.3...3.19.7 FATAL_ERROR)

#-----------------------------------------------------------------------------
# Extension meta-information (must come before project() and find_package(Slicer))
find_package(Slicer COMPONENTS ConfigurePrerequisites REQUIRED)

project(SlicerTractographyTRX)

set(EXTENSION_HOMEPAGE "https://github.com/mcieslak/SlicerTractographyTRX")
set(EXTENSION_CATEGORY "Tractography")
set(EXTENSION_CONTRIBUTORS "Matt Cieslak (University of Pennsylvania)")
set(EXTENSION_DESCRIPTION
  "Load TRX tractography files (.trx) into 3D Slicer as FiberBundle nodes using ITKTractographyTRX.")
set(EXTENSION_ICONURL
  "https://raw.githubusercontent.com/mcieslak/SlicerTractographyTRX/main/SlicerTractographyTRX.png")
set(EXTENSION_SCREENSHOTURLS "")
set(EXTENSION_DEPENDS "NA")

#-----------------------------------------------------------------------------
find_package(Slicer REQUIRED)
include(${Slicer_USE_FILE})

#-----------------------------------------------------------------------------
add_subdirectory(Modules/Scripted/TractographyTRX)

#-----------------------------------------------------------------------------
include(${Slicer_EXTENSION_CPACK})
