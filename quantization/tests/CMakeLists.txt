# 快速单元测试（C++）：不依赖真实权重、assets/mock/ 与设备，与本项目的 L0～L4
# 验收分开报告。每个测试一个可执行文件，ctest 命名与 inference/ 一致（<name>-test /
# add_test(NAME <name>)）。NaN/Inf 用独立进程 quant-numeric-nonfinite 验证非有限值拒绝路径。
set(QUANT_CPP_TESTS
  quant-policy
  dit-policy
  keep-f16
  tensor-layout
  quant-numeric
  quant-numeric-nonfinite
  quant-parallel
)

foreach(name IN LISTS QUANT_CPP_TESTS)
  string(REPLACE "-" "_" src ${name})
  add_executable(${name}-test cpp/test_${src}.cpp)
  target_link_libraries(${name}-test PRIVATE quantization_core)
  target_include_directories(${name}-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cpp ${CMAKE_CURRENT_SOURCE_DIR}/fixtures)
  add_test(NAME ${name} COMMAND ${name}-test)
endforeach()
