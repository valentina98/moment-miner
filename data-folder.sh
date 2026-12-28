#!/bin/sh
# Prints the folder of the index and the clips for make, and asks for it at the first
# start, by the rules of moment_miner/home.py: mm without Docker reads the same file.
own=$HOME/.mm_data
file=${XDG_CONFIG_HOME:-$HOME/.config}/moment-miner/data-folder
# Takes off the quotation marks of a copied path, empty lines above it and what an
# editor on Windows adds.
bare() {
    LC_ALL=C sed "1s/^$(printf '\357\273\277')//; s/^[[:space:]\"']*//; s/[[:space:]\"']*\$//; /./,\$!d"
}
# The whole path of a folder: ~ is the user's own. Not with echo, which reads the
# \n of a typed C:\new as a new line in some shells.
whole() {
    case $1 in
    '~' | '~/'*) printf '%s\n' "$HOME${1#?}" ;;
    /* | '~'*) printf '%s\n' "$1" ;;
    *) printf '%s\n' "$PWD/$1" ;;
    esac
}
# The Makefile puts the folder into its commands as it is, where a shell acts on
# most other characters. The bytes over 177 are letters such as é.
fits() {
    [ -n "$(printf %s "$1" | LC_ALL=C tr -d 'A-Za-z0-9/._+,=@%~\200-\377-')" ] || return 0
    echo "make takes no folder with a space or another special character in its path, only letters, digits and / . _ + , = @ % ~ -" >&2
    return 1
}
folder=
[ ! -f "$file" ] || folder=$(bare < "$file")
# A link was made by hand, often to another drive, so it is a pick as well.
[ -n "$folder" ] || [ ! -L "$own" ] || folder=$own
if [ -n "$folder" ]; then
    folder=$(whole "$folder")
    if [ "$1" = ask ] && [ ! -d "$folder" ]; then
        echo "The folder for the index and the clips is not there: \"$folder\". Connect its drive, or write another folder into $file, or name one with DATA=." >&2
        exit 1
    fi
    if [ "$1" = ask ] && ! fits "$folder"; then
        echo "It is the folder in $file: $folder. Name another one with DATA=, or use mm without Docker." >&2
        exit 1
    fi
    echo "$folder"
    exit
fi
if [ "$1" != ask ] || [ -e "$own" ] || [ ! -t 0 ]; then
    echo "$own"
    exit
fi
echo "Moment Miner keeps its index, the captions and the clips it cuts in one folder." >&2
echo "Best is one on the drive that holds your videos: it works on another computer too," >&2
echo "and on Windows LosslessCut opens a project only from the drive of its video." >&2
while :; do
    printf 'Folder [%s]: ' "$own" >&2
    read -r folder || exit 1
    folder=$(printf '%s\n' "$folder" | bare)
    folder=$(whole "${folder:-$own}")
    folder=${folder%/}
    case $folder in
    '~'*) echo "A path in your own folder begins with ~/." >&2; continue ;;
    esac
    fits "$folder" || continue
    # Without its drive a mount point is an empty folder, which would pass for the picked one.
    [ "$(df -P "$folder" 2>/dev/null | awk 'NR == 2 { print $NF }')" != "$folder" ] || folder=$folder/moment-miner
    mkdir -p "$folder" && [ -w "$folder" ] && break
    echo "Cannot write to $folder." >&2
done
mkdir -p "${file%/*}" && echo "$folder" > "$file" || exit 1
echo "The folder is $folder. To change it, edit $file." >&2
echo "$folder"
