# Non-project Vivado flow for ZERO7 (XC7S25CSGA225-1).
# usage (from repo root):  vivado -mode batch -source vivado/build.tcl [-tclargs synth_only]
# Produces vivado/out/: utilization + timing reports (synthesis report required by the contest), bitstream.
set root [file normalize [file dirname [info script]]/..]
# Vivado splits paths at spaces (e.g. C:/Users/First Last/...): use the Windows 8.3 short path when there is one
if {[string first " " $root] >= 0 && $::tcl_platform(platform) eq "windows"} {
    set root [file join {*}[file split [file attributes $root -shortname]]]
}
set out  $root/vivado/out
file mkdir $out
set part xc7s25csga225-1
set synth_only [expr {[llength $argv] > 0 && [lindex $argv 0] eq "synth_only"}]

read_verilog [list $root/rtl/spi_slave.v $root/rtl/cnn_core.v $root/rtl/zero7_top.v]
read_xdc $root/constraints/zero7_cnn.xdc
set_property include_dirs [list $root/rtl/gen] [current_fileset]

synth_design -top zero7_top -part $part -include_dirs $root/rtl/gen -generic MEMDIR=$root/rtl/gen/ \
    -flatten_hierarchy rebuilt -directive PerformanceOptimized -retiming
report_utilization -file $out/synth_utilization.rpt
report_utilization -hierarchical -file $out/synth_utilization_hier.rpt
report_timing_summary -file $out/synth_timing.rpt
write_checkpoint -force $out/post_synth.dcp
if {$synth_only} { exit }

opt_design
place_design -directive Explore
phys_opt_design
route_design -directive Explore
report_utilization -file $out/impl_utilization.rpt
report_timing_summary -max_paths 20 -file $out/impl_timing.rpt
report_power -file $out/impl_power.rpt
write_checkpoint -force $out/post_route.dcp
write_bitstream -force $out/zero7_cnn.bit
puts "DONE: $out/zero7_cnn.bit"
