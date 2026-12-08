#!/bin/bash
exec ssh -n -o ControlMaster=auto -o ControlPath=/tmp/ssh-%r@%h:%p -o ControlPersist=1800 ${NODE1:?set NODE1=user@host} "$@"
