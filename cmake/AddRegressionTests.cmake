find_package(Python3 COMPONENTS Interpreter REQUIRED)

set(GW_TEST_MPI_RANKS 4 CACHE STRING
    "Number of MPI ranks used by CTest MPI regression tests"
)

set(GW_REFERENCE_H2O_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/regression_tests/h2o_serial"
)

set(GW_REGRESSION_OUTPUT_ROOT
    "${CMAKE_CURRENT_BINARY_DIR}/regression_tests"
)

set(GW_COSMA_CUDA_TEST_ENV "" CACHE STRING
    "Semicolon-separated extra KEY=VALUE environment entries for cosma_cuda_h2o_reference_compute"
)

function(gw_set_test_labels labels)
    set_tests_properties(${ARGN}
        PROPERTIES LABELS "${labels}"
    )
endfunction()

function(gw_add_output_setup test_name test_dir)
    # The setup fixture removes stale results before the compute fixture
    # runs. A compare-only CTest selection still executes both prerequisites.
    foreach(file E_c_before_Pade.out E_c.out gw.out)
        list(APPEND old_outputs "${test_dir}/${file}")
    endforeach()
    add_test(NAME ${test_name}
        COMMAND ${CMAKE_COMMAND} -DOUTPUT_DIR=${test_dir} "-DOLD_OUTPUTS=${old_outputs}"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/PrepareRegressionOutput.cmake")
    set_tests_properties(${test_name} PROPERTIES FIXTURES_SETUP ${test_name})
endfunction()

function(gw_add_component_compare_test test_name reference_dir output_dir rtol atol dependency labels)
    add_test(
        NAME ${test_name}
        COMMAND
            ${Python3_EXECUTABLE}
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/compare_reference.py"
            --reference-file "${reference_dir}/E_c_before_Pade.out"
            --output-file "${output_dir}/E_c_before_Pade.out"
            --rtol ${rtol}
            --atol ${atol}
            --compare-mode components
    )

    set_tests_properties(${test_name}
        PROPERTIES
            FIXTURES_REQUIRED ${dependency}
            LABELS "${labels}"
    )
endfunction()

function(gw_add_energy_summary_compare_test test_name reference_dir output_dir rtol atol dependency labels)
    add_test(
        NAME ${test_name}
        COMMAND
            ${Python3_EXECUTABLE}
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/compare_reference.py"
            --comparison energy-summary
            --reference-file "${reference_dir}/gw.out"
            --output-file "${output_dir}/gw.out"
            --orbital 5
            --rtol ${rtol}
            --atol ${atol}
    )

    set_tests_properties(${test_name}
        PROPERTIES
            FIXTURES_REQUIRED ${dependency}
            LABELS "${labels}"
    )
endfunction()

function(gw_add_h2o_reference_test)
    set(test_dir "${GW_REGRESSION_OUTPUT_ROOT}/h2o_serial")
    set(labels "serial;cpu")

    gw_add_output_setup(serial_h2o_reference_run "${test_dir}")

    add_test(
        NAME serial_h2o_reference_compute
        COMMAND
            ${CMAKE_COMMAND} -E env
            OMP_NUM_THREADS=1
            OPENBLAS_NUM_THREADS=1
            $<TARGET_FILE:gw>
            --input-dir "${GW_REFERENCE_H2O_DIR}"
            --freq-points 200
            --pade-params 16
            --state 5
            --output-dir "${test_dir}"
            --frequency-parallel serial
            --linalg-backend reference
    )

    gw_add_component_compare_test(
        serial_h2o_reference_compare
        "${GW_REFERENCE_H2O_DIR}"
        "${test_dir}"
        1e-8
        1e-8
        serial_h2o_reference_compute
        "${labels}"
    )

    gw_add_energy_summary_compare_test(
        serial_h2o_energy_summary_compare
        "${GW_REFERENCE_H2O_DIR}"
        "${test_dir}"
        1e-5
        1e-5
        serial_h2o_reference_compute
        "${labels}"
    )

    add_test(NAME serial_h2o_pade_curve_compare
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/scripts/compare_reference.py"
            --comparison pade-curve
            --reference-file "${GW_REFERENCE_H2O_DIR}/E_c.out"
            --output-file "${test_dir}/E_c.out"
            --rtol 1e-5 --atol 2e-6)
    set_tests_properties(serial_h2o_pade_curve_compare PROPERTIES
        LABELS "${labels}" FIXTURES_REQUIRED serial_h2o_reference_compute)

    set_tests_properties(serial_h2o_reference_compute
        PROPERTIES
            PROCESSORS 1
            FIXTURES_REQUIRED serial_h2o_reference_run
            FIXTURES_SETUP serial_h2o_reference_compute
    )

    gw_set_test_labels("${labels}"
        serial_h2o_reference_run
        serial_h2o_reference_compute
    )
endfunction()

function(gw_add_h2o_pyscf_test)
    if(NOT GW_ENABLE_PYSCF_TESTS)
        return()
    endif()

    set(reference_dir "${CMAKE_CURRENT_SOURCE_DIR}/regression_tests/h2o_pyscf")
    set(test_dir "${GW_REGRESSION_OUTPUT_ROOT}/h2o_pyscf")
    set(labels "serial;cpu;pyscf")

    gw_add_output_setup(pyscf_h2o_reference_run "${test_dir}")

    add_test(
        NAME pyscf_h2o_reference_compute
        COMMAND
            ${CMAKE_COMMAND} -E env
            OMP_NUM_THREADS=1
            OPENBLAS_NUM_THREADS=1
            $<TARGET_FILE:gw>
            --input-dir "${reference_dir}"
            --freq-points 200
            --pade-params 16
            --state 5
            --output-dir "${test_dir}"
    )

    add_test(
        NAME pyscf_h2o_reference_compare
        COMMAND
            ${Python3_EXECUTABLE}
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/compare_reference.py"
            --reference-file "${reference_dir}/pyscf_E_c_before_Pade.out"
            --output-file "${test_dir}/E_c_before_Pade.out"
            --rtol 1e-2
            --atol 1e-2
            --compare-mode components
    )

    set_tests_properties(pyscf_h2o_reference_compute
        PROPERTIES
            PROCESSORS 1
            FIXTURES_REQUIRED pyscf_h2o_reference_run
            FIXTURES_SETUP pyscf_h2o_reference_compute
    )

    set_tests_properties(pyscf_h2o_reference_compare
        PROPERTIES
            FIXTURES_REQUIRED pyscf_h2o_reference_compute
    )

    gw_set_test_labels("${labels}"
        pyscf_h2o_reference_run
        pyscf_h2o_reference_compute
        pyscf_h2o_reference_compare
    )
endfunction()

function(gw_add_h2o_blas_lapack_test)
    if(NOT GW_ENABLE_BLAS_LAPACK)
        return()
    endif()

    set(test_dir "${GW_REGRESSION_OUTPUT_ROOT}/h2o_blas_lapack")
    set(labels "serial;cpu;lapack")

    gw_add_output_setup(blas_lapack_h2o_reference_run "${test_dir}")

    add_test(
        NAME blas_lapack_h2o_reference_compute
        COMMAND
            ${CMAKE_COMMAND} -E env
            OMP_NUM_THREADS=4
            OPENBLAS_NUM_THREADS=4
            $<TARGET_FILE:gw>
            --input-dir "${GW_REFERENCE_H2O_DIR}"
            --freq-points 200
            --pade-params 16
            --state 5
            --output-dir "${test_dir}"
            --frequency-parallel serial
            --linalg-backend blas-lapack
    )

    gw_add_component_compare_test(
        blas_lapack_h2o_reference_compare
        "${GW_REFERENCE_H2O_DIR}"
        "${test_dir}"
        1e-6
        1e-6
        blas_lapack_h2o_reference_compute
        "${labels}"
    )

    gw_add_energy_summary_compare_test(
        blas_lapack_h2o_energy_summary_compare
        "${GW_REFERENCE_H2O_DIR}"
        "${test_dir}"
        1e-5
        1e-5
        blas_lapack_h2o_reference_compute
        "${labels}"
    )

    set_tests_properties(blas_lapack_h2o_reference_compute
        PROPERTIES
            PROCESSORS ${GW_TEST_MPI_RANKS}
            FIXTURES_REQUIRED blas_lapack_h2o_reference_run
            FIXTURES_SETUP blas_lapack_h2o_reference_compute
    )

    gw_set_test_labels("${labels}"
        blas_lapack_h2o_reference_run
        blas_lapack_h2o_reference_compute
    )
endfunction()

function(gw_add_h2o_mpi_blas_lapack_test)
    if(NOT GW_ENABLE_MPI OR NOT GW_ENABLE_BLAS_LAPACK)
        return()
    endif()

    set(test_dir "${GW_REGRESSION_OUTPUT_ROOT}/h2o_mpi")
    set(labels "mpi;cpu")

    gw_add_output_setup(mpi_h2o_reference_run "${test_dir}")

    add_test(
        NAME mpi_h2o_reference_compute
        COMMAND
            ${CMAKE_COMMAND} -E env
            OMP_NUM_THREADS=2
            OPENBLAS_NUM_THREADS=2
            ${GW_TEST_MPI_LAUNCHER}
            ${GW_TEST_MPI_NUMPROC_FLAG} ${GW_TEST_MPI_RANKS}
            $<TARGET_FILE:gw>
            --input-dir "${GW_REFERENCE_H2O_DIR}"
            --freq-points 200
            --pade-params 16
            --state 5
            --output-dir "${test_dir}"
            --frequency-parallel mpi
            --linalg-backend blas-lapack
    )

    gw_add_component_compare_test(
        mpi_h2o_reference_compare
        "${GW_REFERENCE_H2O_DIR}"
        "${test_dir}"
        1e-6
        1e-6
        mpi_h2o_reference_compute
        "${labels}"
    )

    gw_add_energy_summary_compare_test(
        mpi_h2o_energy_summary_compare
        "${GW_REFERENCE_H2O_DIR}"
        "${test_dir}"
        1e-5
        1e-5
        mpi_h2o_reference_compute
        "${labels}"
    )

    set_tests_properties(mpi_h2o_reference_compute
        PROPERTIES
            PROCESSORS ${GW_TEST_MPI_RANKS}
            FIXTURES_REQUIRED mpi_h2o_reference_run
            FIXTURES_SETUP mpi_h2o_reference_compute
    )

    gw_set_test_labels("${labels}"
        mpi_h2o_reference_run
        mpi_h2o_reference_compute
    )
endfunction()

function(gw_add_h2o_scalapack_test)
    if(NOT GW_ENABLE_MPI OR NOT GW_ENABLE_SCALAPACK)
        return()
    endif()

    set(test_dir "${GW_REGRESSION_OUTPUT_ROOT}/h2o_scalapack")
    set(labels "mpi;cpu;scalapack")

    gw_add_output_setup(scalapack_h2o_reference_run "${test_dir}")

    add_test(
        NAME scalapack_h2o_reference_compute
        COMMAND
            ${CMAKE_COMMAND} -E env
            OMP_NUM_THREADS=2
            OPENBLAS_NUM_THREADS=2
            ${GW_TEST_MPI_LAUNCHER}
            ${GW_TEST_MPI_NUMPROC_FLAG} ${GW_TEST_MPI_RANKS}
            $<TARGET_FILE:gw>
            --input-dir "${GW_REFERENCE_H2O_DIR}"
            --freq-points 200
            --pade-params 16
            --state 5
            --output-dir "${test_dir}"
            --frequency-parallel mpi
            --linalg-backend scalapack
    )

    gw_add_component_compare_test(
        scalapack_h2o_reference_compare
        "${GW_REFERENCE_H2O_DIR}"
        "${test_dir}"
        1e-6
        1e-6
        scalapack_h2o_reference_compute
        "${labels}"
    )

    gw_add_energy_summary_compare_test(
        scalapack_h2o_energy_summary_compare
        "${GW_REFERENCE_H2O_DIR}"
        "${test_dir}"
        1e-5
        1e-5
        scalapack_h2o_reference_compute
        "${labels}"
    )

    set_tests_properties(scalapack_h2o_reference_compute
        PROPERTIES
            PROCESSORS ${GW_TEST_MPI_RANKS}
            FIXTURES_REQUIRED scalapack_h2o_reference_run
            FIXTURES_SETUP scalapack_h2o_reference_compute
    )

    gw_set_test_labels("${labels}"
        scalapack_h2o_reference_run
        scalapack_h2o_reference_compute
    )
endfunction()

function(gw_add_h2o_cosma_cuda_test)
    if(NOT GW_ENABLE_MPI OR NOT GW_ENABLE_COSMA OR NOT GW_COSMA_GPU_CAPABLE)
        return()
    endif()

    set(test_dir "${GW_REGRESSION_OUTPUT_ROOT}/h2o_cosma_cuda")
    set(labels "mpi;cuda;cosma")

    gw_add_output_setup(cosma_cuda_h2o_reference_run "${test_dir}")

    add_test(
        NAME cosma_cuda_h2o_reference_compute
        COMMAND
            ${CMAKE_COMMAND} -E env
            OMP_NUM_THREADS=2
            OPENBLAS_NUM_THREADS=2
            ${GW_COSMA_CUDA_TEST_ENV}
            ${GW_TEST_MPI_LAUNCHER}
            ${GW_TEST_MPI_NUMPROC_FLAG} ${GW_TEST_MPI_RANKS}
            $<TARGET_FILE:gw>
            --input-dir "${GW_REFERENCE_H2O_DIR}"
            --freq-points 200
            --pade-params 16
            --state 5
            --output-dir "${test_dir}"
            --frequency-parallel mpi
            --linalg-backend cosma
    )

    gw_add_component_compare_test(
        cosma_cuda_h2o_reference_compare
        "${GW_REFERENCE_H2O_DIR}"
        "${test_dir}"
        1e-6
        1e-6
        cosma_cuda_h2o_reference_compute
        "${labels}"
    )

    gw_add_energy_summary_compare_test(
        cosma_cuda_h2o_energy_summary_compare
        "${GW_REFERENCE_H2O_DIR}"
        "${test_dir}"
        1e-5
        1e-5
        cosma_cuda_h2o_reference_compute
        "${labels}"
    )

    set_tests_properties(cosma_cuda_h2o_reference_compute
        PROPERTIES
            PROCESSORS ${GW_TEST_MPI_RANKS}
            RESOURCE_LOCK gpu
            FIXTURES_REQUIRED cosma_cuda_h2o_reference_run
            FIXTURES_SETUP cosma_cuda_h2o_reference_compute
    )

    set_tests_properties(
        cosma_cuda_h2o_reference_run
        cosma_cuda_h2o_reference_compute
        PROPERTIES
            LABELS "${labels}"
    )
endfunction()

function(gw_add_h2o_cublas_serial_test)
    if(NOT GW_ENABLE_CUDA)
        return()
    endif()

    set(test_dir "${GW_REGRESSION_OUTPUT_ROOT}/h2o_cublas_serial")
    set(labels "serial;cuda")

    gw_add_output_setup(h2o_cublas_serial_run "${test_dir}")

    add_test(
        NAME h2o_cublas_serial_compute
        COMMAND
            ${CMAKE_COMMAND} -E env
            OMP_NUM_THREADS=1
            OPENBLAS_NUM_THREADS=1
            $<TARGET_FILE:gw>
            --input-dir "${GW_REFERENCE_H2O_DIR}"
            --freq-points 200
            --pade-params 16
            --state 5
            --output-dir "${test_dir}"
            --linalg-backend cublas
            --frequency-parallel serial
    )

    gw_add_component_compare_test(
        h2o_cublas_serial_compare
        "${GW_REFERENCE_H2O_DIR}"
        "${test_dir}"
        1e-6
        1e-6
        h2o_cublas_serial_compute
        "${labels}"
    )

    gw_add_energy_summary_compare_test(
        h2o_cublas_serial_energy_summary_compare
        "${GW_REFERENCE_H2O_DIR}"
        "${test_dir}"
        1e-5
        1e-5
        h2o_cublas_serial_compute
        "${labels}"
    )

    set_tests_properties(h2o_cublas_serial_compute
        PROPERTIES
            PROCESSORS 1
            RESOURCE_LOCK gpu
            FIXTURES_REQUIRED h2o_cublas_serial_run
            FIXTURES_SETUP h2o_cublas_serial_compute
    )

    gw_set_test_labels("${labels}"
        h2o_cublas_serial_run
        h2o_cublas_serial_compute
    )
endfunction()

function(gw_add_h2o_cublas_mpi_test)
    if(NOT GW_ENABLE_CUDA OR NOT GW_ENABLE_MPI)
        return()
    endif()

    set(test_dir "${GW_REGRESSION_OUTPUT_ROOT}/h2o_cublas_mpi")
    set(labels "mpi;cuda")

    gw_add_output_setup(h2o_cublas_mpi_run "${test_dir}")

    add_test(
        NAME h2o_cublas_mpi_compute
        COMMAND
            ${CMAKE_COMMAND} -E env
            OMP_NUM_THREADS=2
            OPENBLAS_NUM_THREADS=2
            ${GW_TEST_MPI_LAUNCHER}
            ${GW_TEST_MPI_NUMPROC_FLAG} ${GW_TEST_MPI_RANKS}
            $<TARGET_FILE:gw>
            --input-dir "${GW_REFERENCE_H2O_DIR}"
            --freq-points 200
            --pade-params 16
            --state 5
            --output-dir "${test_dir}"
            --linalg-backend cublas
            --frequency-parallel mpi
            --tasks-per-gpu 2
    )

    gw_add_component_compare_test(
        h2o_cublas_mpi_compare
        "${GW_REFERENCE_H2O_DIR}"
        "${test_dir}"
        1e-6
        1e-6
        h2o_cublas_mpi_compute
        "${labels}"
    )

    gw_add_energy_summary_compare_test(
        h2o_cublas_mpi_energy_summary_compare
        "${GW_REFERENCE_H2O_DIR}"
        "${test_dir}"
        1e-5
        1e-5
        h2o_cublas_mpi_compute
        "${labels}"
    )

    set_tests_properties(h2o_cublas_mpi_compute
        PROPERTIES
            PROCESSORS ${GW_TEST_MPI_RANKS}
            RESOURCE_LOCK gpu
            FIXTURES_REQUIRED h2o_cublas_mpi_run
            FIXTURES_SETUP h2o_cublas_mpi_compute
    )

    gw_set_test_labels("${labels}"
        h2o_cublas_mpi_run
        h2o_cublas_mpi_compute
    )
endfunction()

gw_add_h2o_reference_test()
gw_add_h2o_pyscf_test()
gw_add_h2o_blas_lapack_test()
gw_add_h2o_mpi_blas_lapack_test()
gw_add_h2o_scalapack_test()
gw_add_h2o_cosma_cuda_test()
gw_add_h2o_cublas_serial_test()
gw_add_h2o_cublas_mpi_test()

add_executable(gw_failure_checks "${CMAKE_CURRENT_SOURCE_DIR}/tests/gw_failure_checks.cpp")
target_link_libraries(gw_failure_checks PRIVATE gwcore)
add_test(NAME gw_failure_checks COMMAND gw_failure_checks)
set_tests_properties(gw_failure_checks PROPERTIES LABELS "cpu;unit" ENVIRONMENT "OMP_NUM_THREADS=2")

set(gw_cli_check "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_cli_paths.py")
if(GW_ENABLE_OPENMP_FREQUENCY_PARALLEL)
    set(gw_cli_flags --openmp)
endif()
add_test(NAME gw_cli_failure_paths
    COMMAND ${Python3_EXECUTABLE} "${gw_cli_check}" ${gw_cli_flags} $<TARGET_FILE:gw> "${GW_REFERENCE_H2O_DIR}")
set_tests_properties(gw_cli_failure_paths PROPERTIES LABELS "cpu;unit" TIMEOUT 60)

if(GW_ENABLE_MPI AND GW_TEST_MPI_RANKS GREATER_EQUAL 2)
    if(GW_ENABLE_SCALAPACK AND GW_TEST_MPI_RANKS GREATER_EQUAL 5)
        set(gw_mpi_cli_flags --scalapack)
    endif()
    add_test(NAME gw_mpi_failure_paths COMMAND ${Python3_EXECUTABLE} "${gw_cli_check}"
        --mpi-launcher "${GW_TEST_MPI_LAUNCHER}" ${gw_mpi_cli_flags}
        $<TARGET_FILE:gw> "${GW_REFERENCE_H2O_DIR}" "--" "${GW_TEST_MPI_NUMPROC_FLAG}")
    set_tests_properties(gw_mpi_failure_paths PROPERTIES LABELS "cpu;mpi" PROCESSORS ${GW_TEST_MPI_RANKS} TIMEOUT 60)
endif()
