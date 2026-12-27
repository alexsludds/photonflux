using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

class Photonflux {
    static void Main() {
        string root = AppDomain.CurrentDomain.BaseDirectory;
        if (!File.Exists(Path.Combine(root, @"runtime\pythonw.exe"))) {
            MessageBox.Show("Extract the whole ZIP file first, then open Photonflux.exe " +
                "from the extracted folder.", "Photonflux");
            return;
        }
        try {
            Process.Start(new ProcessStartInfo(Path.Combine(root, @"runtime\pythonw.exe"),
                "-I -B -X utf8 launch.py") { WorkingDirectory = root, UseShellExecute = false });
        } catch (Exception error) {
            MessageBox.Show(error.Message, "Photonflux");
        }
    }
}
