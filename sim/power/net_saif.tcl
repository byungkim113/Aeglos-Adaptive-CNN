proc wait_for {expr} {
    set c [add_condition -notrace $expr {stop}]
    run all
    remove_condition $c
}
# images 0 and 1 (exit 2), then record while image 2 (full network) computes
wait_for {/tb_net/l0 == 1}
wait_for {/tb_net/l0 == 0}
wait_for {/tb_net/l0 == 1}
wait_for {/tb_net/l0 == 0}
wait_for {/tb_net/l0 == 1}
puts "SAIF start [current_time]"
open_saif net.saif
log_saif [get_objects -r /tb_net/dut/*]
wait_for {/tb_net/l0 == 0}
puts "SAIF stop [current_time]"
close_saif
run all
quit
