# VP815 synthesis handoff

Use the exported directory with `mac.sv`, `engine.sv`, `gemm.sv`, `array.sv` and both Tcl files. Start a licensed ACE environment with its supported Synplify Pro installation. From the export directory run

```sh
ace -b -script_file "$PWD/ace.tcl"
```

ACE creates `ace_run/gemm_array.acxprj` for AC7t1500. Set `GEMM_ACE_OUT` to a new directory for another run. By default the generated SDC constrains the dual-clock design to 600 MHz on `mlp_clk` (`1.6667 ns`) for the MACs and half speed (300 MHz, `3.3333 ns`) on `clk` for the FPGA fabric logic (`engine`, `fabric`, `ddr4_arbiter`, and AXI4 ports). Override with `GEMM_MLP_PERIOD_NS` and/or `GEMM_PERIOD_NS` (setting only one derives the other at a 2:1 ratio). The top is `gemm_array`. Supply phase-aligned 1×/2× clocks from a common PLL, and connect `rst` and the AXI ports in the board shell.

The driver sources `synplify.tcl` inside ACE. ACE generates the Synplify project and manages the resulting netlist. The driver stops after Prepare and exports `utilization.txt`. Check the synthesis log for unresolved modules, unsupported constructs and clock coverage. Inspect mapped MLP72 instances and RAM counts. Generated arithmetic alone does not guarantee MLP inference or its numerical behavior.

This is a core evaluation project. Integrate the VP815 BSP, NoC endpoints, package and speed grade, reset and interface timing, and board constraints separately before running implementation in normal mode. No placement, routing, signoff, bitstream or measured device throughput is included.

The flow follows the [ACE 10.2 user guide](https://www.achronix.com/sites/default/files/docs/ACE_User_Guide_UG070_14.pdf#page=236) and [Achronix synthesis guide](https://www.achronix.com/sites/default/files/docs/Synthesis_User_Guide_UG018_5.pdf#page=36). Tcl mock tests only check script flow and file handling. Verify the tool options with the installed vendor version.

## TC32 export

For the 32-TC design use the files in `build/tc32` together. The top exposes 64 AXI ports that only read B and its scales, one 512-bit `dc_*` AXI4 port and one command port. The command port takes the DDR4 offset and length of a descriptor queue on `queue_base` and `count`, and the tensor cores divide each job between them. No DDR4 traffic uses a NAP. Keep the other 16 fabric initiator NAPs free. In the device configuration enable DDR4 Direct Connect, supply the controller clock/reset or a suitable AXI clock bridge, and bind the weight masters to 64 horizontal NAP responders. Tie unused sidebands per UG096 and supply address translation from logical 64-bit GDDR6 addresses to the NoC map. Consecutive addresses stay in one of the 16 GDDR6 channels, so B must be spread over all of them to get more than a sixteenth of the bandwidth. ACE cannot configure the NAP translation tables yet, so the fabric has to do it. `docs/eight-mac-core.md` describes how. The direct DDR4 port uses 40-bit local addresses with 64-byte aligned single-beat transfers. Allocate ranges within the installed 16 GB. This export also has the router modules `fabric.sv` and `ddr4_arbiter.sv`. `ace.tcl` adds both when they are present.
