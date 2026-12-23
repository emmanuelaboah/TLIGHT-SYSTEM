# TLIGHT controller experiment

The original traffic light experiment used [OpenPLC](https://www.openplcproject.com) and [ScadaBR](https://sourceforge.net/projects/scadabr/). You can run the [offline anomaly detection benchmark](../README.md) directly from the recorded data without either tool.

## Controller source

| File | Purpose |
| --- | --- |
| [traffic_journal.st](structured_text_program/traffic_journal.st) | Structured Text program with the traffic light logic and I/O addresses |
| [plc.xml](plc.xml) | Controller project for the OpenPLC Editor |
| [beremiz.xml](beremiz.xml) | Editor project settings |

## Inspect the experiment

Open this directory as a project in a compatible OpenPLC Editor to inspect the controller and its configuration. For a standalone view of the program, open `structured_text_program/traffic_journal.st`.

To simulate the controller, build the project locally in the editor. The editor writes generated code and compiled files to `build/`. Git ignores that directory.
