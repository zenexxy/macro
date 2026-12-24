// AOTR Macro.exe: opens gui.py with the installed Python, without a console. The same as "AOTR Macro.bat".
// The macro itself stays in the .py files, so an update does not need a new .exe. Build it with build.bat.
using System;
using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Windows.Forms;

[assembly: AssemblyTitle("AOTR Macro")]
[assembly: AssemblyProduct("AOTR Macro")]
[assembly: AssemblyDescription("Opens the AOTR Macro window")]
[assembly: AssemblyVersion("1.0.0.0")]

static class Launcher
{
    const int FileNotFound = 2;

    [STAThread]
    static int Main()
    {
        string folder = AppDomain.CurrentDomain.BaseDirectory;
        string gui = Path.Combine(folder, "gui.py");
        if (!File.Exists(gui))
            return Fail("gui.py is not next to this file.\n\nUnpack the whole ZIP into a folder and open AOTR Macro.exe there. "
                        + "For the desktop, make a shortcut instead of moving the file.");

        string problem = null;
        foreach (string python in new[] { "pyw.exe", "pythonw.exe" })
        {
            var start = new ProcessStartInfo(python, "\"" + gui + "\"");
            start.WorkingDirectory = folder;
            start.UseShellExecute = false;
            try
            {
                using (Process.Start(start)) { }
                return 0;
            }
            catch (Win32Exception exc)
            {
                if (exc.NativeErrorCode != FileNotFound)
                    problem = python + ": " + exc.Message;     // it is there, but Windows does not open it
            }
        }
        if (problem != null)
            return Fail("Python could not be opened.\n\n" + problem);
        return Fail("Python was not found.\n\nInstall it from python.org and tick \"Add to PATH\", then open this again.");
    }

    static int Fail(string message)
    {
        MessageBox.Show(message, "AOTR Macro", MessageBoxButtons.OK, MessageBoxIcon.Error);
        return 1;
    }
}
