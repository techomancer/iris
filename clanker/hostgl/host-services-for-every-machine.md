# Host-call services are registered for every machine, in build_machine

**Keywords:** hostgl,hostcall,register,EINVAL,errno 22,Tezro,Octane,O2,Origin,workstation

**Symptom.** On a Tezro (IP53), `hostgl glxinfo` in IRIX 6.5 said "host call
3000 answered errno 22", while the same guest tools worked on an Indy. Any
machine other than the Indy and Indigo2 showed it.

**Cause.** The services (the hostcall self-test, host GL) were registered only
in `Machine::new` and `Machine::try_new`, the MC/HPC3 machine. The other
machines (Fuel, Tezro, Origin 3000, O2, Octane, Origin 200/2000, Onyx) are
built by their own constructors in `workstation::build_machine`, so the
registry stayed empty. A host call with no service goes on to IRIX as an
ordinary syscall, and IRIX answers EINVAL.

**Rule.** `build_machine` registers the services for every arm except the last
one (`Machine::try_new`, which does it itself). A new machine arm needs
nothing more. Code that builds a machine outside `build_machine` must call
`Machine::register_host_services()` itself. Register once per build:
`iris_hostgl::register()` starts a GL thread each time.

**Checked.** Tezro, IRIX 6.5.30, guest tools proto 2: `hostgl glxinfo` names
"IRIS host OpenGL"; glcheck 4 ok; gltest 161 ok, 6 fail (overlay
pixels); irisgltest 91 ok, 8 fail. Not compared with an Indy run.
