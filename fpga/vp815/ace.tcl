# Launch in a fresh ACE batch process. See UG070 v10.2, page 236.
set root [file dirname [file normalize [info script]]]
set names {mac.sv engine.sv gemm.sv array.sv}
# Only the tensor-core export has the two router modules, and it needs both.
if {[file exists [file join $root fabric.sv]] || [file exists [file join $root ddr4_arbiter.sv]]} {
    lappend names fabric.sv ddr4_arbiter.sv
}
set rtl {}
foreach name $names {
    set rtl_file [file join $root $name]
    if {![file isfile $rtl_file]} { error "Missing exported RTL: $rtl_file" }
    lappend rtl $rtl_file
}

if {[info exists ::env(GEMM_MLP_PERIOD_NS)]} {
    set mlp_period $::env(GEMM_MLP_PERIOD_NS)
    if {![string is double -strict $mlp_period] || !($mlp_period > 0 && $mlp_period < Inf)} {
        error "GEMM_MLP_PERIOD_NS must be a positive finite clock period in ns"
    }
} elseif {[info exists ::env(GEMM_PERIOD_NS)]} {
    set period $::env(GEMM_PERIOD_NS)
    if {![string is double -strict $period] || !($period > 0 && $period < Inf)} {
        error "GEMM_PERIOD_NS must be a positive finite clock period in ns"
    }
    set mlp_period [expr {$period / 2.0}]
} else {
    # Default dual-clock targets: 600 MHz MLP clock, 300 MHz fabric clock.
    set mlp_period [expr {1000.0 / 600.0}]
}

if {[info exists ::env(GEMM_PERIOD_NS)]} {
    set period $::env(GEMM_PERIOD_NS)
    if {![string is double -strict $period] || !($period > 0 && $period < Inf)} {
        error "GEMM_PERIOD_NS must be a positive finite clock period in ns"
    }
} else {
    set period [expr {$mlp_period * 2.0}]
}

set work [file join $root ace_run]
if {[info exists ::env(GEMM_ACE_OUT)]} {
    set work [file normalize $::env(GEMM_ACE_OUT)]
}
set project_file [file join $work gemm_array.acxprj]
if {[file exists $project_file]} {
    error "Project exists, select a fresh directory with GEMM_ACE_OUT: $project_file"
}
file mkdir $work
set sdc [file join $work gemm_array.sdc]
set stream [open $sdc w]
puts $stream [format {create_clock -name clk -period %.9g [get_ports {clk}]} $period]
puts $stream [format {create_clock -name mlp_clk -period %.9g [get_ports {mlp_clk}]} $mlp_period]
close $stream

create_project $project_file -impl impl_1
set_project_option partname AC7t1500
set_project_option flow_mode evaluation
add_project_source_files -rtl $rtl
add_project_source_files -syn_constraint [list $sdc]
add_project_source_files -pnr_constraint [list $sdc]
source [file join $root synplify.tcl]
run_prepare
report_utilization -text -outputfile [list [file join $work utilization.txt]]
save_project
