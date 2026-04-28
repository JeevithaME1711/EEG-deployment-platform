import os

def test_critical_files_exist():
    # The CI pipeline will run this. If these files are missing, it fails the test!
    assert os.path.exists("app.py"), "CRITICAL ERROR: app.py is missing!"
    assert os.path.exists("requirements.txt"), "CRITICAL ERROR: requirements.txt is missing!"
    print("All critical files found. Test passed!")