using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

class Photonflux {
    static void Main() {
        string root = AppDomain.CurrentDomain.BaseDirectory;
        try {
            Process.Start(new ProcessStartInfo(Path.Combine(root, @"runtime\pythonw.exe"),
                "-I -B -X utf8 launch.py") { WorkingDirectory = root, UseShellExecute = false });
        } catch (Exception error) {
            MessageBox.Show(error.Message, "Photonflux");
        }
    }
}
