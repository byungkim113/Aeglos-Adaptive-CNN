# Run from a fresh activity folder for the same Vivado build.
if {[llength $argv] != 1} {error "Expected a routed checkpoint"}
open_checkpoint [lindex $argv 0]
write_verilog -mode funcsim -force routed.v
file copy -force [file join $::env(XILINX_VIVADO) data verilog src glbl.v] glbl.v
close_design
