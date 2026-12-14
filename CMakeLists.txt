cmake_minimum_required(VERSION 3.16)

project(NeuralBoundary2D LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTOUIC ON)
set(CMAKE_AUTORCC ON)

find_package(Qt6 REQUIRED COMPONENTS Core Gui Widgets)

qt_add_executable(NeuralBoundary2D
    WIN32
    Neural_networks-training_sim/main.cpp
    Neural_networks-training_sim/Trainer.h
    Neural_networks-training_sim/Trainer.cpp
    Neural_networks-training_sim/Trainer.ui
    Neural_networks-training_sim/Trainer.qrc
    Neural_networks-training_sim/ErrorGraphWidget.h
    Neural_networks-training_sim/ErrorGraphWidget.cpp
    Neural_networks-training_sim/Process.h
    Neural_networks-training_sim/Process.cpp
)

target_link_libraries(NeuralBoundary2D PRIVATE
    Qt6::Core
    Qt6::Gui
    Qt6::Widgets
)

if(WIN32)
    get_target_property(_qmake_executable Qt6::qmake IMPORTED_LOCATION)
    get_filename_component(_qt_bin_dir "${_qmake_executable}" DIRECTORY)
    find_program(WINDEPLOYQT_EXECUTABLE windeployqt HINTS "${_qt_bin_dir}")

    if(WINDEPLOYQT_EXECUTABLE)
        add_custom_command(TARGET NeuralBoundary2D POST_BUILD
            COMMAND "${WINDEPLOYQT_EXECUTABLE}"
                    --no-translations
                    --compiler-runtime
                    "$<TARGET_FILE:NeuralBoundary2D>"
            COMMENT "Deploying Qt runtime DLLs..."
        )
    endif()
endif()
