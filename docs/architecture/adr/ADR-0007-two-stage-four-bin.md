# ADR-0007: two-stage, four-bin pipeline
**Status:** proposed. Supersedes the six-class baseline if accepted.

**Decision:** a single-class TACO detector finds litter, a crop classifier assigns eight
classes and a router maps them to four bins.

**Why:** the project needs multi-item images and video; TACO is too thin to train
eight detection classes.

**Consequences:** detection and classification are scored separately and end to end;
hazardous evidence is limited to battery classification.
