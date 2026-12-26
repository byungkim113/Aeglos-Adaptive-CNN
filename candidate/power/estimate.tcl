# Reopen the routed checkpoint per capture to avoid mixing modes.
if {[llength $argv] != 1} {error "Expected a routed checkpoint"}
open_checkpoint [lindex $argv 0]
read_saif -strip_path tb_activity/dut -out_file annotation.rpt switching.saif
report_power -file power.rpt
close_design
