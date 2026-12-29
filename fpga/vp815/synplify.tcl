# ACE generates the Synplify Pro project and loads its device libraries.
set_project_option syn_ace_driven_synthesis 1
foreach {name value} {autoselect_top_module 0 top_module gemm_array} {
    if {![catch {get_project_option_is_supported $name} supported] && $supported} {
        set_project_option $name $value
    } else {
        set_impl_option $name $value
    }
}
set_impl_option syn_default_frequency [expr {1000.0 / $period}]
save_project
run_synthesis
save_project
