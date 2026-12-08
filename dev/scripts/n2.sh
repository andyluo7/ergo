#!/bin/bash
exec ssh -n -o ControlMaster=auto -o ControlPath=/tmp/ssh-%r@%h:%p -o ControlPersist=1800 ${NODE2:?set NODE2=user@host} "$@"
