Set shell = CreateObject("WScript.Shell")
Set fileSystem = CreateObject("Scripting.FileSystemObject")
appPath = fileSystem.BuildPath(fileSystem.GetParentFolderName(WScript.ScriptFullName), "DiffPIRLab.exe")
shell.Run """" & appPath & """", 0, False
