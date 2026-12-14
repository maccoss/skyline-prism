# Skyline-PRISM (C#) dotnet-vNEXT Release Notes

Working draft for the next C# (.NET) release. Append entries as they land on the development branch;
rename to `RELEASE_NOTES_dotnet-v{version}.md` at release time - the release workflow publishes this file
as the GitHub Release description and fails if it is missing.

## New Features

## Bug Fixes

- **Fixed: started from a Skyline release, the tool claimed to be connected and then failed without saying
  why.** Connecting to the running document needs Skyline's JSON-RPC interface, which so far only
  Skyline-daily has. A Skyline release launches the tool anyway, so the status bar read "Connected to
  Skyline", the document was added as "the open (unsaved) document", and the report lists stayed empty. The
  tool now checks for the JSON-RPC pipe before using it, and when only Skyline's older tool pipe is there it
  says which Skyline it was started from (for example "Skyline 26.1.0.142"), that Skyline-daily is needed
  for now and installs beside Skyline - or, from an old Skyline-daily, to restart or update it - and carries on
  without the connection, where exported reports and closed `.sky` documents still work. The check is on
  the pipe, not the version number, so a Skyline release that has the interface will connect.
- **Fixed: the Tool Store's Documentation page expanded PRISM as an acronym.** PRISM is a name, not an
  acronym, and the page no longer spells it out, matching the rest of the documentation.

## Performance

## Breaking Changes
