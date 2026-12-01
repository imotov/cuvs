# Java and Lucene Maven releases

Release tags build both modules using the existing CUDA matrix. The release
gather job downloads each module's artifacts from the same workflow run, keeps
the CUDA builds in separate directories, and creates one Maven repository tree
per coordinate:

- `com.nvidia.cuvs:cuvs-java`
- `com.nvidia.cuvs.lucene:cuvs-lucene-10.X` for every module registered in the
  release source's `java/cuvs-lucene/pom.xml` (currently 10.2 through 10.6)
- `com.nvidia.cuvs.lucene:cuvs-lucene-parent` (POM only)
- `com.nvidia.cuvs.lucene:cuvs-lucene` (POM-only relocation to `cuvs-lucene-10.2`)

`assemble_maven_repo.py` takes the unclassified jar, sources, javadoc, and POM
from the highest numeric CUDA version in the matrix. This preserves the existing
higher-CUDA selection for common release artifacts and avoids merging
same-named jars from separate builds. Java retains each native architecture/CUDA
classifier. Lucene retains each versioned module's attached
`jar-with-dependencies` assembly. Its uploaded build tree includes
the reactor's `target/` and every child module's `target/`, preserving their
separate directories. Flattened POMs supply standalone coordinates and resolved
Java dependencies. POM-only artifacts require no JARs. Test jars and other Maven
target directory contents are excluded.

Every input POM must match the release tag after normalizing a zero-padded patch
number. Lucene's POM must depend on the same Java version. Conflicting native
classifiers, missing required artifacts, invalid JARs, and unexpected build
directories fail gathering before publication. Every CUDA build must contain the
complete Lucene reactor; the relocation must point to a coordinate in this
release. The highest-CUDA build supplies the entire Lucene publication set.

Both modules use the shared Maven publisher with automatic publication enabled.
Lucene waits for the Java publisher's `PUBLISHED` output, so its dependency is
released first. Javadoc JARs remain part of the Maven publications. Website
documentation for Java and Lucene is part of the existing cuVS Fern docs.
The publication jobs run on release tags and on nightly builds (see Snapshots
below); branch and pull-request builds never publish.

## Snapshots

Nightly builds publish the same set of coordinates, as `YY.MM.P-SNAPSHOT`, to
the Sonatype snapshot repository
(`https://central.sonatype.com/repository/maven-snapshots`). The shared
publisher picks that destination itself for any build that is not a release
tag, and it accepts only versions ending in `-SNAPSHOT`.

The checked-in POMs carry the plain release version, so every CI script that
runs Maven (`ci/build_java.sh`, `ci/build_lucene.sh`, `ci/test_java.sh`,
`ci/test_lucene.sh`) first runs `java/ci/use_snapshot_version.sh`. In GitHub
Actions, on anything but a release build (a release tag, or
`build_type: release-candidate`, the rule `rapids-is-release-build` applies), it
appends `-SNAPSHOT` to every `CUVS_JAVA#VERSION_UPDATE_MARKER`
section and to the `VERSION=` lines of `java/build.sh` and
`java/cuvs-lucene/build.sh`. Pull-request builds are stamped too, so they cover
the snapshot build even though they do not publish. The gather job then runs
`assemble_maven_repo.py --snapshot`, which expects the `-SNAPSHOT` of the
source's `VERSION` file and rejects unstamped builds. Run locally, the script
changes nothing unless given `--force`.

A snapshot upload reports no `deployment-state`, so Lucene publication waits only
for the Java publisher job to succeed. Snapshot runs upload their Maven trees as
`<module>_maven_repo_snapshot_<run id>`: the shared publisher's concurrency group
is keyed on the artifact name, and GitHub keeps only one pending job per group, so
with a shared name a nightly could displace a release publication, or another
branch's nightly, waiting in the queue.

Only nightlies of `main` and `release/*` publish; a manual dispatch of another ref
builds but does not publish. A dispatch on those branches builds whatever `sha` it
is given, so, as for the nightly conda packages, everyone with permission to
dispatch the workflow is trusted with the snapshot coordinates. Known
limitations, all accepted for snapshots:

- Snapshots are published when the build succeeds, before `test.yaml` runs the
  Java and Lucene test suites, as the nightly conda packages are.
- Between cutting `release/YY.MM` and the version bump on `main`, both branches
  carry the same `VERSION`, so both nightlies publish `YY.MM.0-SNAPSHOT` and the
  last one to finish wins.
- The snapshot publisher deploys coordinates one at a time, cuvs-java first. A
  nightly that is cancelled or fails after that (a Sonatype error on one Lucene
  coordinate, say) leaves a newer cuvs-java next to older Lucene modules, which
  depend on the floating `-SNAPSHOT` of cuvs-java, until the next nightly
  publishes successfully. Pin a dated snapshot build if that matters.

The Sonatype namespaces must have
snapshot publishing enabled in the Central Publisher Portal. To consume them,
add the snapshot repository to the build:

```xml
<repositories>
  <repository>
    <id>central-snapshots</id>
    <url>https://central.sonatype.com/repository/maven-snapshots</url>
    <releases><enabled>false</enabled></releases>
    <snapshots><enabled>true</enabled></snapshots>
  </repository>
</repositories>
```

## Configuration and rollout

Use the existing `GPG_PRIVATE_KEY`, `GPG_PASSPHRASE`, `MAVEN_DEPLOY_USERNAME`, and
`MAVEN_DEPLOY_TOKEN` conventions. The Sonatype token must authorize the Java and
Lucene namespaces, including every Lucene coordinate. The Central Publisher Portal
API checks account namespace access directly; no staging profile is used.
Confirm namespace and account access during rollout.

Only one system should publish these coordinates for a release; retire the
legacy manual publishing path at cutover.

The shared publisher prerequisite is
[shared-workflows #660](https://github.com/rapidsai/shared-workflows/pull/660).
It adds a coordinate manifest, POM-only packaging, full Portal package-URL
verification, and recovery tied to the complete publication set. The caller sets
`primary-artifact-id: cuvs-lucene` to select the primary workflow output coordinate.
The `deployment-state: PUBLISHED` output covers the entire Lucene set.

Rollout order:

1. Merge the shared publisher, including its mixed JAR/POM-only coordinate tests
   and resumed-publication verification.
2. Confirm signing credentials and Sonatype namespace access;
   validate the full CUDA matrix's uploaded layout and signed bundle in the
   release environment.
3. Merge this caller and ensure it is present on the branch being tagged. Retire
   manual publishing and verify Java reaches `PUBLISHED` before the complete
   Lucene set is published. Check Maven resolution through the old relocation
   coordinates as well as every versioned coordinate.

Run `pre-commit run test-maven-assembly --all-files` to check Maven assembly
without building Java or CUDA. The PR checks run the same hook.

The complete matrix build and Sonatype namespace authorization still require
validation in the release environment. No separate Java docs dispatcher or
Javadoc website upload is required for this Maven release path.
