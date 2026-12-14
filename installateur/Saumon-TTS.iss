; Installateur Windows, fabriqué par .github/workflows/installateur.yml avec Inno Setup 6.
; Sans droits administrateur. Il copie l'application, puis laisse faire saumon_tts/windows_install.py.

#ifndef Version
  #define Version "0.0.0"
#endif

[Setup]
AppId=Saumon-TTS
AppName=Saumon-TTS
AppVersion={#Version}
AppVerName=Saumon-TTS
AppPublisher=creepysaumon
AppPublisherURL=https://github.com/creepysaumon/Saumon-TTS
UninstallDisplayName=Saumon-TTS
UninstallDisplayIcon={app}\saumon_tts\assets\icon.ico
DefaultDirName={autopf}\Saumon-TTS
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17134
DisableDirPage=no
DisableProgramGroupPage=yes
DirExistsWarning=no
WizardStyle=modern
SetupIconFile=..\saumon_tts\assets\icon.ico
Compression=lzma2
SolidCompression=yes
OutputDir=..\dist
OutputBaseFilename=Saumon-TTS-Setup

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"
Name: "fr"; MessagesFile: "compiler:Languages\French.isl"
Name: "es"; MessagesFile: "compiler:Languages\Spanish.isl"
Name: "pt"; MessagesFile: "compiler:Languages\BrazilianPortuguese.isl"

[Messages]
en.SelectDirLabel3=Setup will install [name] into the following folder. If you already use Saumon-TTS, choose its current folder: your settings and voices are kept.
fr.SelectDirLabel3=[name] sera installé dans le dossier suivant. Si tu utilises déjà Saumon-TTS, choisis son dossier actuel : tes réglages et tes voix sont conservés.
es.SelectDirLabel3=[name] se instalará en la siguiente carpeta. Si ya usas Saumon-TTS, elige su carpeta actual: tus ajustes y tus voces se conservan.
pt.SelectDirLabel3=O [name] será instalado na seguinte pasta. Se você já usa o Saumon-TTS, escolha a pasta atual: suas configurações e vozes são mantidas.

[CustomMessages]
en.Components=Downloading components (2 to 4 GB, this can take a while)...
fr.Components=Téléchargement des composants (2 à 4 Go, cela peut être long)...
es.Components=Descargando componentes (de 2 a 4 GB, puede tardar)...
pt.Components=Baixando componentes (2 a 4 GB, pode demorar)...
en.Failed=The components could not be installed.
fr.Failed=Les composants n'ont pas pu être installés.
es.Failed=No se han podido instalar los componentes.
pt.Failed=Não foi possível instalar os componentes.
en.Incomplete=Saumon-TTS is not ready yet: run this installer again to finish. What is already downloaded is kept.
fr.Incomplete=Saumon-TTS n'est pas encore prêt : relance cet installateur pour terminer. Ce qui est déjà installé est gardé.
es.Incomplete=Saumon-TTS aún no está listo: ejecuta de nuevo este instalador para terminar. Lo ya instalado se conserva.
pt.Incomplete=O Saumon-TTS ainda não está pronto: execute este instalador de novo para terminar. O que já foi instalado é mantido.
en.StillOpen=Saumon-TTS is open: close it, then try again.
fr.StillOpen=Saumon-TTS est ouvert : ferme-le, puis recommence.
es.StillOpen=Saumon-TTS está abierto: ciérralo e inténtalo de nuevo.
pt.StillOpen=O Saumon-TTS está aberto: feche-o e tente de novo.
en.DeleteConfig=Also delete your settings, voices and sounds (config folder)? This cannot be undone.
fr.DeleteConfig=Supprimer aussi tes réglages, tes voix et tes sons (dossier config) ? C'est définitif.
es.DeleteConfig=¿Eliminar también tus ajustes, voces y sonidos (carpeta config)? No se puede deshacer.
pt.DeleteConfig=Excluir também suas configurações, vozes e sons (pasta config)? Não é possível desfazer.

[Tasks]
Name: desktopicon; Description: "{cm:CreateDesktopIcon}"

[InstallDelete]
; Code d'une version précédente : jamais config, data ni python
Type: filesandordirs; Name: "{app}\saumon_tts"
Type: filesandordirs; Name: "{app}\.installation"

[Files]
Source: "..\dist\Saumon-TTS\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion
Source: "..\dist\runtime\*"; DestDir: "{app}\.installation"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{autoprograms}\Saumon-TTS"; Filename: "{app}\python\pythonw.exe"; Parameters: "main.py"; WorkingDir: "{app}"; IconFilename: "{app}\saumon_tts\assets\icon.ico"
Name: "{autodesktop}\Saumon-TTS"; Filename: "{app}\python\pythonw.exe"; Parameters: "main.py"; WorkingDir: "{app}"; IconFilename: "{app}\saumon_tts\assets\icon.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\python\pythonw.exe"; Parameters: "main.py"; WorkingDir: "{app}"; Description: "{cm:LaunchProgram,Saumon-TTS}"; Flags: postinstall nowait skipifsilent; Check: Ready

[UninstallDelete]
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\saumon_tts"
Type: filesandordirs; Name: "{app}\scripts"
Type: filesandordirs; Name: "{app}\.installation"
Type: filesandordirs; Name: "{app}\.maj-en-cours"
Type: filesandordirs; Name: "{app}\data\models"
Type: files; Name: "{app}\data\*.log"
Type: files; Name: "{app}\data\installation-a-finir"
Type: files; Name: "{app}\Saumon-TTS*.lnk"
Type: dirifempty; Name: "{app}\data"
Type: dirifempty; Name: "{app}"

[Code]
var
  Failed: Boolean;
  LastError: String;

function Ready: Boolean;
begin
  Result := not Failed;
end;

function AppIsOpen: Boolean;
var
  Stream: TFileStream;
  Name: String;
begin
  Result := False;
  Name := ExpandConstant('{app}\python\pythonw.exe');
  if FileExists(Name) then
    try
      Stream := TFileStream.Create(Name, fmOpenReadWrite);
      Stream.Free;
    except
      Result := True;
    end;
end;

function After(const S, Prefix: String): String;
begin
  Result := Copy(S, Length(Prefix) + 1, Length(S));
end;

{ Barre qui défile quand la durée est inconnue : pip décompresse plusieurs minutes sans rien dire }
procedure ShowProgress(Percent: Integer);
begin
  if (Percent < 0) or (Percent >= 100) then
    WizardForm.ProgressGauge.Style := npbstMarquee
  else begin
    WizardForm.ProgressGauge.Style := npbstNormal;
    WizardForm.ProgressGauge.Position := Percent;
  end;
end;

{ Lignes écrites par windows_install.py --fenetre }
procedure OnProgress(const S: String; const Error, FirstLine: Boolean);
begin
  if Pos('@etape ', S) = 1 then begin
    WizardForm.StatusLabel.Caption := Copy(S, 10, Length(S));  { après « @etape 1 » }
    WizardForm.FilenameLabel.Caption := '';
    ShowProgress(-1);
    Log(S);
  end else if Pos('@avance ', S) = 1 then
    ShowProgress(StrToIntDef(After(S, '@avance '), -1))
  else if Pos('@detail ', S) = 1 then
    WizardForm.FilenameLabel.Caption := Copy(After(S, '@detail '), 1, 90)
  else begin
    if Pos('@erreur ', S) = 1 then
      LastError := After(S, '@erreur ');
    Log(S);
  end;
end;

procedure CancelComponents(Sender: TObject);
begin
  SaveStringToFile(ExpandConstant('{app}\.installation\annuler'), '1', False);
  WizardForm.CancelButton.Enabled := False;
end;

procedure InstallComponents;
var
  Code: Integer;
  Started: Boolean;
begin
  WizardForm.CancelButton.OnClick := @CancelComponents;
  WizardForm.ProgressGauge.Min := 0;
  WizardForm.ProgressGauge.Max := 100;
  repeat
    LastError := '';
    Code := -1;
    DeleteFile(ExpandConstant('{app}\.installation\annuler'));
    WizardForm.StatusLabel.Caption := CustomMessage('Components');
    WizardForm.CancelButton.Visible := True;
    WizardForm.CancelButton.Enabled := True;
    Started := ExecAndLogOutput(ExpandConstant('{app}\.installation\python.exe'),
      '-X utf8 -m saumon_tts.windows_install --fenetre --langue ' + ActiveLanguage, ExpandConstant('{app}'),
      SW_HIDE, ewWaitUntilTerminated, Code, @OnProgress);
    WizardForm.CancelButton.Enabled := False;
    ShowProgress(0);
    Failed := (not Started) or (Code <> 0);
    if not Failed then
      break;
    Log('Composants : code ' + IntToStr(Code));
  until SuppressibleMsgBox(CustomMessage('Failed') + #13#10#13#10 + LastError, mbError, MB_RETRYCANCEL, IDCANCEL) = IDCANCEL;
  DelTree(ExpandConstant('{app}\.installation'), True, True, True);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then
    InstallComponents;
end;

procedure CurPageChanged(CurPageID: Integer);
begin
  if (CurPageID = wpFinished) and Failed then
    WizardForm.FinishedLabel.Caption := CustomMessage('Incomplete');
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Result := '';
  if AppIsOpen then
    Result := CustomMessage('StillOpen');
end;

function InitializeUninstall: Boolean;
begin
  Result := True;
  while Result and AppIsOpen do
    Result := SuppressibleMsgBox(CustomMessage('StillOpen'), mbError, MB_RETRYCANCEL, IDCANCEL) = IDRETRY;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if (CurUninstallStep = usPostUninstall) and DirExists(ExpandConstant('{app}\config')) then
    if SuppressibleMsgBox(CustomMessage('DeleteConfig'), mbConfirmation, MB_YESNO or MB_DEFBUTTON2, IDNO) = IDYES then begin
      DelTree(ExpandConstant('{app}\config'), True, True, True);
      RemoveDir(ExpandConstant('{app}'));
    end;
end;
