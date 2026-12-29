import csv

def scale_csv(input_file, output_file, factor):
    with open(input_file, mode='r', newline='') as infile, \
         open(output_file, mode='w', newline='') as outfile:
        reader = csv.reader(infile)
        writer = csv.writer(outfile)
        
        for row in reader:
            new_row = []
            for cell in row:
                try:
                    new_row.append(float(cell) * factor)
                except ValueError:
                    new_row.append(cell)  # Keep text/headers as-is
            writer.writerow(new_row)

# Example usage:
scale_csv('tracks/2022 Michigan Endurance June - One Lap.csv', 'tracks/2022 Endurance.csv', 25/30)
